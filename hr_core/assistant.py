import argparse
import calendar
import json
import re
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import TypedDict

from docx import Document
from langgraph.graph import END, START, StateGraph

DATA = Path(__file__).resolve().parent / "data"
SOURCES = json.loads((DATA / "sources.json").read_text(encoding="utf-8"))
SETTINGS = json.loads((DATA / "settings.json").read_text(encoding="utf-8"))
YEAR = SETTINGS["year"]
HOLIDAYS = {(1, day) for day in range(1, 9)} | {
    (2, 23), (3, 8), (5, 1), (5, 9), (6, 12), (11, 4),
}
TOPICS = {
    "vacation": ("L115", "L120", "L122", "L123", "L125", "H1"),
    "trip": ("T168", "T501", "T217", "H2"),
    "sick": ("S3", "S7", "S14", "S2026", "B24", "B25"),
}


class RequestError(ValueError):
    """Уточнение или случай вне области прототипа."""


def required(data, *fields):
    missing = [name for name in fields if data.get(name) is None or data[name] == ""]
    if missing:
        raise RequestError("Заполните поля: " + ", ".join(missing))


def money(value):
    try:
        number = Decimal(str(value))
        if number.is_finite() and 0 <= number <= Decimal("1000000000"):
            return number
    except InvalidOperation:
        pass
    raise RequestError("Сумма должна быть неотрицательным числом до 1 млрд руб.")


def cash(value):
    return str(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def days(data):
    required(data, "start", "end")
    try:
        start, end = (date.fromisoformat(data[key]) for key in ("start", "end"))
    except (TypeError, ValueError) as error:
        raise RequestError("Введите даты в формате ГГГГ-ММ-ДД.") from error
    if start > end:
        raise RequestError("Дата окончания должна быть не раньше даты начала.")
    if start.year != YEAR or end.year != YEAR:
        raise RequestError(f"Расчёт в прототипе доступен для периодов внутри {YEAR} года.")
    return [start + timedelta(days=offset) for offset in range((end - start).days + 1)]


def consultation(data, candidates):
    required(data, "question")
    question = data["question"]
    if not isinstance(question, str) or len(question) > 1000:
        raise RequestError("Введите текст вопроса длиной до 1000 символов.")
    # Сравнение префиксов учитывает распространённые русские словоформы.
    def terms(text):
        return {word[:5] for word in re.findall(r"[а-яё0-9]{3,}", text.lower().replace("ё", "е"))}
    query = terms(question)
    generic = terms("отпуск командировка больничный сколько какие как можно компания")
    specific = query - generic
    if not specific:
        specific = query - terms("сколько какие как можно компания")
    scored = [
        (len(specific & terms(SOURCES[key]["tags"])), key)
        for key in candidates
    ]
    best = max((score for score, _ in scored), default=0)
    if not best:
        raise RequestError("По этому вопросу в базе нет подходящего основания. Уточните, что вас интересует.")
    selected = [key for score, key in scored if score == best][:3]
    if data["topic"] == "trip" and "T217" in selected and "H2" not in selected:
        selected.append("H2")
    return {"answer": [SOURCES[key]["text"] for key in selected], "source_ids": selected}


def draft_fields(data):
    required(data, "employee", "department", "approver")
    for field in ("employee", "department", "approver"):
        if not isinstance(data[field], str) or not data[field].strip():
            raise RequestError(f"Введите текст в поле {field}.")
    return [
        f"Кому: {data['approver']}",
        f"От кого: {data['employee']}, {data['department']}",
        f"Организация: {SETTINGS['company_name']}",
    ]


def vacation(data, _):
    period = days(data)
    holidays = [day.isoformat() for day in period if (day.month, day.day) in HOLIDAYS]
    used = len(period) - len(holidays)
    balance = data.get("hr_balance_days")
    if balance is not None and (type(balance) is not int or balance < 0):
        raise RequestError("Остаток из кадровой системы укажите целым неотрицательным числом.")
    result = {
        "annual_basic_days": SETTINGS["statutory_vacation_days"],
        "calendar_days_in_range": len(period),
        "vacation_days": used,
        "excluded_holidays": holidays,
        "remaining_from_hr_balance": balance - used if balance is not None and balance >= used else None,
        "source_ids": ["L115", "L120", "L123", "H1"],
    }
    alerts = ["Согласуйте даты с учётом графика отпусков."]
    if balance is None:
        alerts.append("Для персонального остатка нужны данные кадровой системы.")
    elif balance < used:
        alerts.append("Запрошено больше дней, чем в указанном остатке. Обсудите даты или отпуск авансом с HR.")
    if data.get("document"):
        if not used or balance is None or balance < used:
            alerts.append("Чтобы подготовить черновик, укажите период с днями отпуска и подтверждённый достаточный остаток.")
        else:
            lines = draft_fields(data)
            lines += [
                "Прошу предоставить мне ежегодный оплачиваемый отпуск "
                f"с {period[0]:%d.%m.%Y} по {period[-1]:%d.%m.%Y} включительно "
                f"продолжительностью {used} календ. дн.",
            ]
            if data.get("work_year"):
                lines.append(f"За рабочий год: {data['work_year']}.")
            if holidays:
                lines.append("Нерабочие праздничные дни исключены из продолжительности отпуска.")
            result["draft"] = {"title": "Заявление на отпуск", "lines": lines}
    result["notes"] = alerts
    return result


def trip(data, _):
    period = days(data)
    required(data, "domestic", "daily_return")
    if data["domestic"] is not True:
        raise RequestError("Зарубежные поездки передайте в HR. Прототип рассчитывает командировки по России.")
    if type(data["daily_return"]) is not bool:
        raise RequestError("Укажите решение работодателя о возможности ежедневно возвращаться домой.")
    paid = 0 if data["daily_return"] else len(period)
    rate = Decimal(SETTINGS["domestic_daily_rub"])
    tax_limit = Decimal(SETTINGS["domestic_tax_free_daily_rub"])
    result = {
        "calendar_days": len(period),
        "per_diem_days": paid,
        "company_daily_rub": cash(rate),
        "per_diem_rub": cash(rate * paid),
        "per_diem_above_ndfl_exemption_rub": cash(max(rate - tax_limit, Decimal(0)) * paid),
        "notes": ["Ставка учебная. Проезд и жильё считаются отдельно по документам."],
        "source_ids": ["T168", "T501", "T217", "H2"],
    }
    if data.get("document"):
        required(data, "route", "purpose")
        lines = draft_fields(data)
        lines.extend([
            f"Прошу согласовать служебную поездку с {period[0]:%d.%m.%Y} "
            f"по {period[-1]:%d.%m.%Y} включительно.",
            f"Маршрут: {data['route']}.",
            f"Цель поездки: {data['purpose']}.",
            f"Плановые суточные по учебному положению: {result['per_diem_rub']} руб.",
        ])
        result["draft"] = {"title": "Заявка на командировку", "lines": lines}
        result["notes"].append("Письменное решение о направлении оформляет работодатель.")
    return result


def sick(data, _):
    period = days(data)
    required(data, "standard_case", "tenure_months", "earnings_by_year")
    if data["standard_case"] is not True:
        raise RequestError("Передайте расчёт в бухгалтерию. Поддерживается только стандартная болезнь или "
                           "бытовая травма самого работника по действующему трудовому договору.")
    tenure = data["tenure_months"]
    if type(tenure) is not int or tenure < 0:
        raise RequestError("Страховой стаж укажите в полных месяцах.")
    caps = SETTINGS["annual_caps_rub"]
    earnings = data["earnings_by_year"]
    if not isinstance(earnings, dict) or set(earnings) != set(caps):
        raise RequestError("Укажите облагаемый взносами заработок отдельно за 2024 и 2025 годы.")
    counted = {year: min(money(earnings[year]), Decimal(cap)) for year, cap in caps.items()}
    mrot = Decimal(SETTINGS["mrot_rub"])
    percent = 100 if tenure >= 96 else 80 if tenure >= 60 else 60
    average = max(sum(counted.values()) / 730, mrot * 24 / 730)
    ordinary = average * percent / 100
    daily = []
    for day in period:
        floor = mrot / calendar.monthrange(day.year, day.month)[1]
        daily.append(floor if tenure < 6 else max(ordinary, floor))
    employer = Decimal(cash(sum(daily[:3])))
    fund = Decimal(cash(sum(daily[3:], Decimal(0))))
    return {
        "days": len(period),
        "earnings_used_rub": {year: cash(amount) for year, amount in counted.items()},
        "insurance_tenure_percent": percent,
        "under_six_months_limit_applied": tenure < 6,
        "average_daily_earnings_rub": cash(average),
        "monthly_floor_daily_rub": {
            day.strftime("%Y-%m"): cash(mrot / calendar.monthrange(day.year, day.month)[1])
            for day in period
        },
        "employer_days": min(len(period), 3),
        "sfr_days": max(len(period) - 3, 0),
        "employer_gross_rub": cash(employer),
        "sfr_gross_rub": cash(fund),
        "gross_total_rub": cash(employer + fund),
        "notes": [
            "Предварительная сумма до НДФЛ. Округление до копеек отдельно по каждому плательщику.",
            "Стандартный случай: полная ставка, без районного коэффициента, замены расчётных лет, "
            "приостановления договора, исключаемых периодов и иных специальных условий. "
            "Передайте расчёт в бухгалтерию, если хотя бы одно условие не выполнено.",
        ],
        "source_ids": ["S3", "S7", "S14", "S2026", "B24", "B25"],
    }


class State(TypedDict, total=False):
    request: dict
    candidates: tuple[str, ...]
    result: dict


def search(state):
    topic = state["request"].get("topic")
    if not isinstance(topic, str) or topic not in TOPICS:
        raise RequestError("Выберите тему: vacation, trip или sick.")
    return {"candidates": TOPICS[topic]}


OPERATIONS = {"consult": consultation, "vacation": vacation, "trip": trip, "sick": sick}


def execute(state):
    data = state["request"]
    action = data.get("action", "consult")
    if not isinstance(action, str) or action not in ("consult", data["topic"]):
        raise RequestError("Выберите консультацию или расчёт в рамках указанной темы.")
    return {"result": OPERATIONS[action](data, state["candidates"])}


def cite(state):
    result = state["result"].copy()
    ids = result.pop("source_ids")
    if not set(ids).issubset(state["candidates"]):
        raise ValueError("Ответ использует источник вне выбранной темы.")
    result["sources"] = [{"id": key, **{k: v for k, v in SOURCES[key].items() if k != "tags"}} for key in ids]
    return {"result": {"status": "ok", **result}}


def build_graph():
    graph = StateGraph(State)
    graph.add_node("select_sources", search)
    graph.add_node("check_or_consult", execute)
    graph.add_node("attach_sources", cite)
    graph.add_edge(START, "select_sources")
    graph.add_edge("select_sources", "check_or_consult")
    graph.add_edge("check_or_consult", "attach_sources")
    graph.add_edge("attach_sources", END)
    return graph.compile()


GRAPH = build_graph()


def handle(request):
    try:
        if not isinstance(request, dict):
            raise RequestError("Передайте один запрос в виде объекта JSON.")
        return GRAPH.invoke({"request": request})["result"]
    except RequestError as error:
        return {"status": "needs_review", "message": str(error)}


def write_docx(draft, path):
    document = Document()
    for line in draft["lines"][:3]:
        document.add_paragraph(line)
    document.add_heading(draft["title"], level=1)
    for line in draft["lines"][3:]:
        document.add_paragraph(line)
    document.add_paragraph("Дата ____________     Подпись ____________")
    document.save(path)


def main():
    parser = argparse.ArgumentParser(description="Помощник сотрудников демо-компании")
    parser.add_argument("request", type=Path, help="Файл с запросом JSON")
    parser.add_argument("--docx", type=Path, help="Путь к черновику Word")
    args = parser.parse_args()
    try:
        result = handle(json.loads(args.request.read_text(encoding="utf-8")))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.docx and "draft" in result:
        write_docx(result["draft"], args.docx)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
