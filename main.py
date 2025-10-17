import os
import json
import tempfile
import base64
import subprocess
import time
from pathlib import Path
from flask import Flask, request, jsonify
from github import Github
from openai import OpenAI
from groq import Groq
import requests

# ---------------- CONFIG ----------------
SERVER_SECRET = os.environ.get("SERVER_SECRET")
GITHUB_PAT = os.environ.get("GITHUB_PAT")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
GROK_API_KEY = os.environ.get("GROK_API_KEY")

if not all([SERVER_SECRET, GITHUB_PAT, OPENAI_API_KEY, GROK_API_KEY]):
    raise EnvironmentError("Missing SERVER_SECRET, GITHUB_PAT, or OPENAI_API_KEY")

app = Flask(__name__)
gh = Github(GITHUB_PAT)
openai_client = OpenAI(api_key=OPENAI_API_KEY)
grok_client = Groq(api_key=GROK_API_KEY)

BUILD_DIR = Path("./generated_apps")
BUILD_DIR.mkdir(exist_ok=True)

# ---------------- HELPERS ----------------

def verify_secret(req_json):
    return req_json.get("secret") == SERVER_SECRET

def safe_repo_name(task):
    safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in task.lower())
    return f"{safe}-{int(time.time())}"

def run_cmd(cmd, cwd=None):
    subprocess.run(cmd, cwd=cwd, check=True)

def call_llm_generate_app(brief: str):
    """
    Calls the LLM API to generate a minimal app.
    Returns a dict {path: content, ...}
    """
    prompt = f"""
You are a code generator. Produce a JSON object mapping file paths to file contents.
Each file should be plain text (no base64).
Create a minimal static web app that satisfies this brief:

{brief}

Constraints:
- Use only HTML, CSS, and JavaScript.
- Must run fully client-side (no server).
- Include a README.md that explains setup and usage.
- Include an MIT LICENSE.
- Entry point must be index.html.
Return ONLY valid JSON with this structure:
{{
  "index.html": "<html>...</html>",
  "README.md": "# ...",
  "LICENSE": "MIT License ..."
}}
    """

    response = grok_client.chat.completions.create(
        model="openai/gpt-oss-20b",  # or gpt-4o-mini, etc.
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ]
        # input=prompt,
        # temperature=0.2,
        # max_output_tokens=3000,
    )

    # Extract text output
    text = response.choices[0].message.content.strip()

    # Try to parse JSON (strip code fences if present)
    if text.startswith("```"):
        text = text.split("```")[1]
        text = text.split("\n", 1)[1] if "\n" in text else text

    try:
        files = json.loads(text)
    except json.JSONDecodeError:
        raise ValueError("LLM did not return valid JSON: " + text[:200])
    return files

def write_files(files: dict, folder: Path):
    for path, content in files.items():
        file_path = folder / path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")

def create_repo_on_github(repo_name):
    user = gh.get_user()
    repo = user.create_repo(repo_name, private=False, has_wiki=False, has_issues=False)
    return repo

def git_push_to_github(repo_url, local_dir):
    """Pushes code to both main and gh-pages branches."""
    run_cmd(["git", "init"], cwd=local_dir)
    run_cmd(["git", "add", "."], cwd=local_dir)
    run_cmd(["git", "commit", "-m", "Initial commit"], cwd=local_dir)
    run_cmd(["git", "branch", "-M", "main"], cwd=local_dir)
    auth_url = repo_url.replace("https://", f"https://{GITHUB_PAT}@")
    run_cmd(["git", "remote", "add", "origin", auth_url], cwd=local_dir)
    run_cmd(["git", "push", "-u", "origin", "main"], cwd=local_dir)

    # Create gh-pages branch for static site
    run_cmd(["git", "checkout", "-b", "gh-pages"], cwd=local_dir)
    run_cmd(["git", "push", "-u", "origin", "gh-pages"], cwd=local_dir)


def enable_github_pages(owner: str, repo_name: str):
    """Enable GitHub Pages via REST API (source: gh-pages branch)."""
    api_url = f"https://api.github.com/repos/{owner}/{repo_name}/pages"
    headers = {
        "Authorization": f"token {GITHUB_PAT}",
        "Accept": "application/vnd.github+json"
    }
    data = {"source": {"branch": "gh-pages", "path": "/"}}
    r = requests.put(api_url, headers=headers, json=data, timeout=15)
    if r.status_code not in (200, 201, 204):
        raise RuntimeError(f"Failed to enable GitHub Pages: {r.status_code} {r.text}")

    # Optionally verify the Pages URL is live
    pages_url = f"https://{owner}.github.io/{repo_name}/"
    print(f"Enabled GitHub Pages for {repo_name}: {pages_url}")
    # Wait until it returns 200 (takes a few seconds)
    for i in range(10):
        try:
            resp = requests.get(pages_url, timeout=5)
            if resp.status_code == 200:
                break
        except Exception:
            pass
        time.sleep(3)
    return pages_url

# ---------------- ENDPOINT ----------------

@app.route("/api/build", methods=["POST"])
def api_build():
    req = request.get_json(force=True)

    # 1️⃣ Verify secret
    if not verify_secret(req):
        return jsonify({"error": "Invalid secret"}), 401

    # 2️⃣ Parse
    email = req.get("email")
    task = req.get("task")
    brief = req.get("brief", "")
    attachments = req.get("attachments", [])

    # 3️⃣ LLM generate app
    try:
        files = call_llm_generate_app(brief)
    except Exception as e:
        return jsonify({"error": f"LLM generation failed: {e}"}), 500

    # 4️⃣ Create local folder
    repo_name = safe_repo_name(task)
    local_dir = BUILD_DIR / repo_name
    local_dir.mkdir()

    write_files(files, local_dir)

    # Add any attachments (e.g., base64 images)
    for att in attachments:
        name, url = att.get("name"), att.get("url", "")
        if url.startswith("data:"):
            header, b64 = url.split(",", 1)
            data = base64.b64decode(b64)
            (local_dir / name).write_bytes(data)

    # 5️⃣ Create repo + push
    try:
        repo = create_repo_on_github(repo_name)
        git_push_to_github(repo.clone_url, local_dir)
    except Exception as e:
        return jsonify({"error": f"GitHub push failed: {e}"}), 500

    # 6️⃣ Compute metadata
    repo_url = repo.html_url
    commit_sha = repo.get_commits()[0].sha
    pages_url = f"https://{repo.owner.login}.github.io/{repo.name}/"

    # ✅ Return response
    return jsonify({
        "email": email,
        "task": task,
        "repo_url": repo_url,
        "commit_sha": commit_sha,
        "pages_url": pages_url
    }), 200

# ---------------- MAIN ----------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

