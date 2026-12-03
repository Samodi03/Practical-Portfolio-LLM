# PUSL 3205 Tool-Using AI Agent

This project implements a local Ollama/LangChain agent with:

- Windows Calculator automation
- Date and time
- Notepad writing
- File search and creation
- System information
- Short-term conversation memory for the latest 10 turns (cleared on exit)
- Long-term user facts saved and searched in SQLite (`memory.db`)
- Local TF-IDF RAG search over `.txt`, `.md`, and text-based `.pdf` files,
  with page citations for PDFs

## Run

```powershell
cd C:\Users\DELL\Downloads\labsheet6
python -m pip install -r requirements.txt
ollama pull llama3.2:3b
python main.py
```

Example prompts:

```text
Calculate 25 x 4
What is the date today?
Open Notepad and write Hello Students
Find all PDF files in D:\MSC AI
Create a file called test.txt in D:\MSC AI with Hello World
Show my computer specifications
My name is Alex
What is my name?
What is the main subject in PUSL 3205?
```

Test long-term memory by entering `My name is Alex`, then `What is my name?`.
The name is saved in SQLite and remains available after restarting the app.
Recent conversation turns are kept only for the current run.

Add `.txt`, `.md`, or text-based `.pdf` university documents to `knowledge/`
and restart the agent to rebuild the local index. PDF search results include
the source filename and page number. Scanned PDFs need OCR before indexing.

## Exercise: Multiple tools

Create the requested directory and run the non-interactive tool test:

```powershell
New-Item -ItemType Directory -Force 'D:\MSC AI'
python test_tools.py
```

The test opens Calculator, searches for PDF files in `D:\MSC AI`, creates
`D:\MSC AI\test.txt`, and prints date/system information. Run the main agent
afterward to test the Notepad prompt interactively.

## Google Calendar and n8n

The agent can list today's primary-calendar events and create events using the
Google Calendar API. Calendar access uses OAuth 2.0, not an API key:

1. In Google Cloud Console, create/select a project and enable **Google Calendar API**.
2. Configure the OAuth consent screen. If the app is in Testing, add your Google
   account under **Test users**.
3. Create an OAuth client ID with application type **Desktop app** and download
   its JSON file.
4. Save the downloaded file as `credentials.json` in this project folder, or set
   `GOOGLE_CALENDAR_CREDENTIALS` to its full path. Keep this file private.
5. Install the updated dependencies and run the agent:

   ```powershell
   python -m pip install -r requirements.txt
   python main.py
   ```

The first calendar request opens a Google sign-in/consent page. Approve access;
the app saves a refresh token in `token.json` for later runs. Keep that file
private too. Both files are excluded from Git. To use different locations, set
`GOOGLE_CALENDAR_TOKEN` to the token file path.

Try prompts such as:

```text
What's on my Google Calendar today?
Create an event called Project meeting from 2026-12-04T14:00 to 2026-12-04T15:00 in Asia/Colombo
```

Event times use ISO date/time values and default to `Asia/Colombo`; provide an
IANA time zone when the event is in another region.

Docker Desktop is not included in this repository. To run n8n, after installing Docker Desktop, run:

```powershell
docker volume create n8n_data
docker run -d --name n8n --restart unless-stopped -p 5678:5678 `
  -e GENERIC_TIMEZONE=Asia/Colombo `
  -e TZ=Asia/Colombo `
  -e N8N_ENFORCE_SETTINGS_FILE_PERMISSIONS=true `
  -v n8n_data:/home/node/.n8n `
  docker.n8n.io/n8nio/n8n
```

Open `http://localhost:5678/` and configure the Ollama Chat Model node with
`http://host.docker.internal:11434`. Configure Google Calendar using OAuth2 credentials
created in Google Cloud Console. Google Sheets, Docs, and Gmail should use separate
OAuth2 credentials or a shared approved OAuth app.
