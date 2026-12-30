"""The few GitHub REST calls the bot needs."""
import json
import urllib.error
import urllib.request

MARKER = "<!-- ci-triage-bot -->"


class _DropAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """Logs redirect to blob storage, which must not receive the GitHub token."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            new.remove_header("Authorization")
        return new


_opener = urllib.request.build_opener(_DropAuthOnRedirect)


class GitHub:
    def __init__(self, repo: str, token: str, api: str = "https://api.github.com"):
        self.base, self.token = f"{api}/repos/{repo}", token

    def _call(self, method: str, path: str, body: dict | None = None) -> bytes:
        request = urllib.request.Request(
            self.base + path,
            method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with _opener.open(request, timeout=60) as response:
            return response.read()

    def _pages(self, path: str, key: str | None = None):
        page = 1
        while True:
            sep = "&" if "?" in path else "?"
            data = json.loads(self._call("GET", f"{path}{sep}per_page=100&page={page}"))
            items = data[key] if key else data
            yield from items
            if len(items) < 100:
                return
            page += 1

    def failed_jobs(self, run_id: int) -> list[dict]:
        jobs = self._pages(f"/actions/runs/{run_id}/jobs?filter=latest", "jobs")
        return [job for job in jobs if job["conclusion"] in ("failure", "timed_out")]

    def job_log(self, job_id: int) -> str:
        return self._call("GET", f"/actions/jobs/{job_id}/logs").decode("utf-8", "replace")

    def pull_request(self, run_id: int) -> int | None:
        run = json.loads(self._call("GET", f"/actions/runs/{run_id}"))
        if run["pull_requests"]:
            return run["pull_requests"][0]["number"]
        # GitHub leaves pull_requests empty for forks, so look the commit up instead.
        try:
            pulls = list(self._pages(f"/commits/{run['head_sha']}/pulls"))
        except urllib.error.HTTPError as error:
            if error.code in (404, 422):
                return None
            raise
        return next((pull["number"] for pull in pulls if pull["state"] == "open"), None)

    def upsert_comment(self, pr: int, body: str) -> None:
        """Edit the bot's own comment if there is one, so re-runs do not pile up."""
        body = f"{MARKER}\n{body}"
        for comment in self._pages(f"/issues/{pr}/comments"):
            if comment["body"].startswith(MARKER) and comment["user"]["type"] == "Bot":
                self._call("PATCH", f"/issues/comments/{comment['id']}", {"body": body})
                return
        self._call("POST", f"/issues/{pr}/comments", {"body": body})
