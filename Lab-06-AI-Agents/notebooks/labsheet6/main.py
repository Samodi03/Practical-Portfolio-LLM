import ast
from contextlib import closing
import datetime
import os
import platform
import re
import sqlite3
import subprocess
import time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from pathlib import Path

import psutil
import pyautogui
import pymupdf
from google.auth.exceptions import RefreshError
from googleapiclient.errors import HttpError
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path(__file__).resolve().parent
MEMORY_DB = BASE_DIR / "memory.db"
KNOWLEDGE_DIR = BASE_DIR / "knowledge"
CALENDAR_SCOPES = [
    "https://www.googleapis.com/auth/calendar.events",
    "https://www.googleapis.com/auth/calendar.readonly",
]


def init_memory() -> None:
    with closing(sqlite3.connect(MEMORY_DB)) as connection:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )


def safe_calculate(expression: str) -> float:
    expression = expression.replace("×", "*").replace("÷", "/").replace("x", "*")

    def evaluate(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp):
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                return left ** right
        raise ValueError("Only +, -, *, /, ** and parentheses are allowed")

    return evaluate(ast.parse(expression, mode="eval"))


@tool
def calculator(expression: str) -> str:
    """Calculate a mathematical expression and open Windows Calculator."""
    try:
        result = safe_calculate(expression)
        subprocess.Popen(["calc.exe"])
        time.sleep(1.5)
        pyautogui.hotkey("ctrl", "a")
        pyautogui.write(expression.replace("**", "^").replace("*", "*").replace("/", "/"), interval=0.03)
        pyautogui.press("enter")
        return f"{expression} = {result:g}"
    except (ZeroDivisionError, SyntaxError, ValueError) as error:
        return f"Calculation error: {error}"


@tool
def date_and_time() -> str:
    """Get the current local date and time."""
    now = datetime.datetime.now()
    return now.strftime("%A, %d %B %Y at %I:%M:%S %p")


@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and write the provided text."""
    subprocess.Popen(["notepad.exe"])
    time.sleep(1.0)
    pyautogui.write(text, interval=0.02)
    return f"Opened Notepad and wrote: {text}"


@tool
def file_search(directory: str, pattern: str) -> str:
    """Search for files in a directory by name or extension, for example *.pdf."""
    root = Path(directory).expanduser()
    if not root.is_dir():
        return f"Directory not found: {directory}"
    matches = sorted(str(path) for path in root.rglob(pattern) if path.is_file())
    if not matches:
        return f"No files matching '{pattern}' were found in {root}"
    return "\n".join(matches[:100])


@tool
def file_create(path: str, content: str) -> str:
    """Create a text file at the supplied path with the supplied content."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Created file: {target}"


@tool
def system_information() -> str:
    """Get operating system, processor, memory, and disk information."""
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage(str(Path.home().anchor or "C:\\"))
    return (
        f"OS: {platform.system()} {platform.release()}\n"
        f"Processor: {platform.processor() or 'Unavailable'}\n"
        f"RAM: {memory.total / (1024**3):.2f} GB "
        f"({memory.percent}% used)\n"
        f"Disk: {disk.total / (1024**3):.2f} GB "
        f"({disk.percent}% used)"
    )


@tool
def memory_save(content: str) -> str:
    """Save useful information that should be remembered for later conversations."""
    init_memory()
    with closing(sqlite3.connect(MEMORY_DB)) as connection:
        with connection:
            connection.execute(
                "INSERT INTO memories (content, created_at) VALUES (?, ?)",
                (content, datetime.datetime.now().isoformat()),
            )
    return f"Saved to memory: {content}"


@tool
def memory_search(query: str) -> str:
    """Search previously saved user information by keyword."""
    init_memory()
    words = [word for word in query.lower().split() if len(word) > 2]
    with closing(sqlite3.connect(MEMORY_DB)) as connection:
        with connection:
            rows = connection.execute(
                "SELECT content FROM memories ORDER BY id DESC"
            ).fetchall()
    matches = []
    for (content,) in rows:
        if not words or any(word in content.lower() for word in words):
            matches.append(content)
    return "\n".join(matches[:10]) if matches else "No matching memories found."


def get_google_calendar_service():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    credentials_path = Path(
        os.environ.get(
            "GOOGLE_CALENDAR_CREDENTIALS",
            str(BASE_DIR / "credentials.json"),
        )
    ).expanduser()
    token_path = Path(
        os.environ.get("GOOGLE_CALENDAR_TOKEN", str(BASE_DIR / "token.json"))
    ).expanduser()
    if not credentials_path.is_file():
        raise FileNotFoundError(
            f"OAuth client JSON not found at {credentials_path}. "
            "Download a Google OAuth Desktop app client JSON and configure "
            "GOOGLE_CALENDAR_CREDENTIALS or save it as credentials.json."
        )

    credentials = None
    if token_path.is_file():
        credentials = Credentials.from_authorized_user_file(
            str(token_path), CALENDAR_SCOPES
        )

    if not (
        credentials
        and credentials.valid
        and credentials.has_scopes(CALENDAR_SCOPES)
    ):
        if (
            credentials
            and credentials.expired
            and credentials.refresh_token
            and credentials.has_scopes(CALENDAR_SCOPES)
        ):
            credentials.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(credentials_path), CALENDAR_SCOPES
            )
            credentials = flow.run_local_server(port=0)

    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(credentials.to_json(), encoding="utf-8")
    return build("calendar", "v3", credentials=credentials, cache_discovery=False)


def parse_calendar_datetime(value: str, time_zone: str) -> datetime.datetime:
    try:
        parsed = datetime.datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(
            "Use an ISO date/time such as 2026-12-03T14:00."
        ) from error
    try:
        zone = ZoneInfo(time_zone)
    except ZoneInfoNotFoundError as error:
        raise ValueError(f"Unknown IANA time zone: {time_zone}") from error
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=zone)
    return parsed.astimezone(zone)


def format_calendar_event(event: dict, local_timezone) -> str:
    start = event.get("start", {})
    end = event.get("end", {})
    title = event.get("summary", "(No title)")
    if "dateTime" not in start:
        return f"All day - {title}"

    start_time = datetime.datetime.fromisoformat(
        start["dateTime"].replace("Z", "+00:00")
    ).astimezone(local_timezone)
    end_value = end.get("dateTime")
    if end_value:
        end_time = datetime.datetime.fromisoformat(
            end_value.replace("Z", "+00:00")
        ).astimezone(local_timezone)
        time_range = (
            f"{start_time.strftime('%I:%M %p')} - "
            f"{end_time.strftime('%I:%M %p')}"
        )
    else:
        time_range = start_time.strftime("%I:%M %p")
    return f"{time_range} - {title}"


@tool
def calendar_today_schedule() -> str:
    """List today's events from the primary Google Calendar in local time."""
    now = datetime.datetime.now().astimezone()
    day_start = datetime.datetime.combine(now.date(), datetime.time.min).astimezone()
    tomorrow = now.date() + datetime.timedelta(days=1)
    day_end = datetime.datetime.combine(tomorrow, datetime.time.min).astimezone()
    try:
        service = get_google_calendar_service()
        response = (
            service.events()
            .list(
                calendarId="primary",
                timeMin=day_start.isoformat(),
                timeMax=day_end.isoformat(),
                singleEvents=True,
                orderBy="startTime",
                maxResults=250,
            )
            .execute()
        )
    except FileNotFoundError as error:
        return f"Google Calendar setup required: {error}"
    except RefreshError as error:
        return f"Google Calendar authentication failed: {error}"
    except HttpError as error:
        return f"Google Calendar API error (HTTP {error.status_code}): {error.reason}"

    events = response.get("items", [])
    if not events:
        return "There are no events scheduled for today."
    local_timezone = now.tzinfo
    return "\n".join(
        format_calendar_event(event, local_timezone) for event in events
    )


@tool
def calendar_create_event(
    summary: str,
    start_time: str,
    end_time: str,
    time_zone: str = "Asia/Colombo",
    description: str = "",
) -> str:
    """Create a Google Calendar event. Give ISO start/end times and an IANA time zone."""
    title = summary.strip()
    if not title:
        return "Event creation error: the event title cannot be empty."
    try:
        start = parse_calendar_datetime(start_time, time_zone)
        end = parse_calendar_datetime(end_time, time_zone)
    except ValueError as error:
        return f"Event creation error: {error}"
    if end <= start:
        return "Event creation error: the end time must be after the start time."

    event = {
        "summary": title,
        "start": {"dateTime": start.isoformat(), "timeZone": time_zone},
        "end": {"dateTime": end.isoformat(), "timeZone": time_zone},
    }
    if description.strip():
        event["description"] = description.strip()

    try:
        created = (
            get_google_calendar_service()
            .events()
            .insert(calendarId="primary", body=event)
            .execute()
        )
    except FileNotFoundError as error:
        return f"Google Calendar setup required: {error}"
    except RefreshError as error:
        return f"Google Calendar authentication failed: {error}"
    except HttpError as error:
        return f"Google Calendar API error (HTTP {error.status_code}): {error.reason}"

    result = f"Created calendar event: {title}"
    if created.get("htmlLink"):
        result += f"\n{created['htmlLink']}"
    return result


def build_rag_index():
    documents = []
    sources = []
    for path in sorted(KNOWLEDGE_DIR.glob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() == ".pdf":
            with pymupdf.open(path) as pdf:
                for page_number, page in enumerate(pdf, start=1):
                    text = page.get_text().strip()
                    if text:
                        documents.append(text)
                        sources.append(f"{path.name}, Page: {page_number}")
        elif path.suffix.lower() in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8")
            if text.strip():
                documents.append(text)
                sources.append(path.name)
    if not documents:
        return None
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(documents)
    return vectorizer, matrix, documents, sources


RAG_INDEX = build_rag_index()


@tool
def rag_search(query: str) -> str:
    """Search local university text and PDF knowledge files with source citations."""
    if RAG_INDEX is None:
        return "No university knowledge documents were found in the knowledge folder."
    vectorizer, matrix, documents, sources = RAG_INDEX
    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, matrix).flatten()
    best = scores.argsort()[::-1][:3]
    results = []
    for index in best:
        if scores[index] > 0:
            results.append(f"[Source: {sources[index]}]\n{documents[index]}")
    return "\n\n".join(results) if results else "No relevant university information found."


TOOLS = [
    calculator,
    date_and_time,
    open_notepad,
    file_search,
    file_create,
    system_information,
    memory_save,
    memory_search,
    rag_search,
    calendar_today_schedule,
    calendar_create_event,
]


SYSTEM_PROMPT = """You are a university tool-using AI assistant.
Use the provided tools when a request needs calculation, memory, date/time,
Windows automation, file operations, system information, or university knowledge.
For statements such as "My name is Alex", save it using memory_save.
For questions such as "What is my name?", use memory_search.
For university subjects or course information, use rag_search and answer from
the retrieved material. Cite the source details returned by the tool; if it
finds no relevant material, say so instead of guessing.
Use calendar_today_schedule for today's calendar and calendar_create_event to
create an event when its title, start, end, and time zone are clear. Ask for
missing event details rather than guessing.
Keep answers concise and report the result of tool actions.
Ask before destructive or unsafe actions."""


def main() -> None:
    init_memory()
    llm = ChatOllama(model="llama3.2:3b", temperature=0)
    agent = create_agent(llm, tools=TOOLS, system_prompt=SYSTEM_PROMPT)
    working_memory: list[dict[str, str]] = []

    def remember(role: str, content: str) -> None:
        working_memory.append({"role": role, "content": content})
        del working_memory[:-20]

    def respond(content: str) -> None:
        print(f"Agent: {content}\n")
        remember("assistant", content)

    print("Tool-Using University Assistant")
    print("Short-term memory: recent conversation turns stay available until exit.")
    print("Long-term memory: saved facts are stored in SQLite.\n")
    print("Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        remember("user", user_input)

        if re.search(r"(?i)\b(date|time|today)\b", user_input) and not re.search(
            r"(?i)\b(calendar|schedule|meeting|event)\b", user_input
        ):
            respond(date_and_time.invoke({}))
            continue

        calculator_match = re.match(
            r"(?i)^calculate\s+(.+)$", user_input
        )
        if calculator_match:
            expression = calculator_match.group(1).strip().rstrip("?")
            respond(calculator.invoke({"expression": expression}))
            continue

        notepad_match = re.match(
            r"(?i)^open\s+notepad\s+(?:and\s+)?write\s+(.+)$", user_input
        )
        if notepad_match:
            text = notepad_match.group(1).strip()
            respond(open_notepad.invoke({"text": text}))
            continue

        pdf_search_match = re.match(
            r"(?i)^find\s+all\s+(\w+)\s+files?\s+in\s+(.+)$", user_input
        )
        if pdf_search_match:
            extension = pdf_search_match.group(1).lower()
            directory = pdf_search_match.group(2).strip().rstrip(".")
            respond(
                file_search.invoke(
                    {"directory": directory, "pattern": "*." + extension}
                )
            )
            continue

        file_create_match = re.match(
            r"(?i)^create\s+(?:a\s+)?file\s+(?:called\s+)?(.+?)\s+in\s+(.+?)\s+with\s+(.+)$",
            user_input,
        )
        if file_create_match:
            filename = file_create_match.group(1).strip()
            directory = file_create_match.group(2).strip()
            content = file_create_match.group(3).strip()
            path = str(Path(directory).expanduser() / filename)
            respond(file_create.invoke({"path": path, "content": content}))
            continue

        if re.search(r"(?i)\b(computer specifications|system information|specifications)\b", user_input):
            respond(system_information.invoke({}))
            continue

        memory_match = re.match(r"(?i)^my name is\s+(.+)$", user_input)
        if memory_match:
            name = memory_match.group(1).strip().rstrip(".")
            memory_save.invoke({"content": f"User's name is {name}"})
            respond(f"Nice to meet you, {name}! I will remember that.")
            continue
        if __import__("re").search(r"(?i)\b(what is|what's)\s+(my\s+)?name\b", user_input):
            result = memory_search.invoke({"query": "name"})
            if result == "No matching memories found.":
                respond("I don't know your name yet.")
            else:
                names = []
                for line in result.splitlines():
                    marker = "User's name is "
                    if marker in line:
                        names.append(line.split(marker, 1)[1].strip())
                    elif line.strip():
                        names.append(line.strip())
                respond(
                    f"Your name is {names[0]}."
                    if names
                    else "I don't know your name yet."
                )
            continue

        response = agent.invoke({"messages": working_memory})
        message = response["messages"][-1]
        respond(message.text)


if __name__ == "__main__":
    main()
