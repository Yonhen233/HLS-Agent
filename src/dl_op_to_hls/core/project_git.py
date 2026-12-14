"""Task-local source history. No remote, oracle, build output or model Git access.

The coordinator holds the project lease. Every ref mutation uses compare-and-swap
and a durable intent. Worktree selection is a separate recoverable transition;
Git and the planner checkpoint are deliberately not treated as one transaction.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


def _save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


def _key(value):
    return hashlib.sha256(value.encode()).hexdigest()[:24]


class ProjectGit:
    VERSION = 1

    def __init__(self, root, files, *, read_only=False):
        self.root = Path(root)
        self.read_only = read_only
        self.files = sorted(Path(n).as_posix() for n in files)
        self.main = self.root / "candidate"
        self.state_path = self.root / "source_branches.json"
        self.ops = self.root / "source_operations"
        if not read_only:
            self.ops.mkdir(exist_ok=True)
        self.hooks = self.root / "empty_git_hooks"
        if not read_only:
            self.hooks.mkdir(exist_ok=True)
        self.executable = shutil.which("git")
        if not self.executable:
            raise ValueError("Git is required for versioned project sources")
        self.env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
        self.env.update(
            GIT_CONFIG_NOSYSTEM="1",
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_TERMINAL_PROMPT="0",
            GIT_LITERAL_PATHSPECS="1",
            GIT_AUTHOR_NAME="HLS Runtime",
            GIT_AUTHOR_EMAIL="runtime@localhost",
            GIT_COMMITTER_NAME="HLS Runtime",
            GIT_COMMITTER_EMAIL="runtime@localhost",
        )
        git_dir = self.main / ".git"
        if git_dir.exists() and (not git_dir.is_dir() or git_dir.resolve() != git_dir):
            raise ValueError("Main source Git directory was redirected")
        if read_only and (not git_dir.is_dir() or not self.state_path.is_file()):
            raise ValueError("Source history is missing from archived evidence")
        if not git_dir.exists():
            self.run("init", "-b", "main", "--template=", cwd=self.main)
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_bytes())
            if self.state.get("version") != self.VERSION:
                raise ValueError("Unsupported project source history policy")
        else:
            # Contract is pinned before this bootstrap. Resuming it never imports
            # an arbitrary user repository or changes a previous run's layout.
            self.state = {
                "version": self.VERSION,
                "active": "main",
                "branches": {
                    "main": {
                        "path": "candidate",
                        "ref": "refs/heads/main",
                        "kind": "working",
                        "purpose": "Original task implementation",
                        "ready": True,
                    }
                },
            }
            self.sync("Initial allowlisted sources")
            self.save()
        for name, branch in self.state["branches"].items():
            expected = "candidate" if name == "main" else "worktrees/" + name
            if (
                branch["path"] != expected
                or branch["ref"] != "refs/heads/" + name
                or (name != "main" and not re.fullmatch(r"[bd]-[0-9a-f]{24}", name))
            ):
                raise ValueError("Invalid managed worktree identity")
            self.directory(name)
        if read_only:
            if any(not json.loads(p.read_bytes())["done"] for p in self.ops.glob("*.json")):
                raise ValueError("Source transaction is unfinished; evidence requires owner review")
        else:
            self.recover_refs()

    def run(self, *args, cwd=None, data=None, allow_missing=False):
        if self.read_only and args[0] not in {"rev-parse", "ls-tree", "cat-file", "for-each-ref"}:
            raise ValueError("Archived source access is read-only")
        result = subprocess.run(
            [
                self.executable,
                "-c",
                "core.autocrlf=false",
                "-c",
                "core.safecrlf=false",
                "-c",
                "core.longpaths=true",
                "-c",
                "core.hooksPath=" + str(self.hooks),
                "-c",
                "commit.gpgsign=false",
                "-c",
                "core.attributesFile=" + os.devnull,
                "-C",
                str(cwd or self.main),
                *args,
            ],
            input=data,
            capture_output=True,
            env=self.env,
            timeout=30,
            shell=False,
        )
        if result.returncode and not allow_missing:
            # Do not include environment, model inputs or arbitrary command text.
            raise ValueError(
                "Managed source Git operation failed: " + result.stderr.decode("utf-8", errors="replace")[:1200]
            )
        return result.stdout

    def save(self):
        if self.read_only:
            raise ValueError("Archived source access is read-only")
        _save(self.state_path, self.state)

    @property
    def active(self):
        return self.state["active"]

    def directory(self, name=None):
        branch = self.state["branches"][name or self.active]
        path = self.root / branch["path"]
        if path.resolve() != path or not path.is_relative_to(self.root):
            raise ValueError("Managed worktree path was redirected")
        control = path / ".git"
        if control.is_file():
            pointer = control.read_text(encoding="utf-8").strip()
            if not pointer.startswith("gitdir: "):
                raise ValueError("Invalid worktree control file")
            managed = (path / pointer[8:]).resolve()
            common = self.main / ".git"
            if not managed.is_relative_to(common / "worktrees"):
                raise ValueError("Worktree points outside the task Git repository")
            if (managed / "commondir").exists():
                actual = (managed / (managed / "commondir").read_text().strip()).resolve()
                if actual != common:
                    raise ValueError("Worktree common repository was redirected")
        metadata = managed if control.is_file() else control
        if metadata.exists():
            head = (metadata / "HEAD").read_text().strip()
            if head != "ref: " + branch["ref"]:
                raise ValueError("Managed worktree HEAD differs from its branch")
        return path

    def head(self, name=None):
        ref = self.state["branches"][name or self.active]["ref"]
        return self.run("rev-parse", "--verify", ref, allow_missing=True).decode().strip() or None

    def _apply_ref(self, path, intent):
        if (
            not re.fullmatch(r"refs/(?:heads|candidates)/[a-zA-Z0-9_/-]+", intent["ref"])
            or not re.fullmatch(r"[0-9a-f]{40,64}", intent["new"])
            or (intent["old"] is not None and not re.fullmatch(r"[0-9a-f]{40,64}", intent["old"]))
            or path.stem != _key(intent["ref"] + str(intent["old"]) + intent["new"])
        ):
            raise ValueError("Pending source operation identity is invalid")
        current = self.run("rev-parse", "--verify", intent["ref"], allow_missing=True).decode().strip() or None
        if current == intent["old"]:
            self.run("update-ref", intent["ref"], intent["new"], intent["old"] or "0" * 40)
        elif current != intent["new"]:
            raise ValueError("Source ref changed during a pending operation; preserve for owner review")
        intent["done"] = True
        _save(path, intent)

    def set_ref(self, ref, commit, *, expected="read-current"):
        if not re.fullmatch(r"refs/(?:heads|candidates)/[a-zA-Z0-9_/-]+", ref):
            raise ValueError("Invalid managed source ref")
        old = self.run("rev-parse", "--verify", ref, allow_missing=True).decode().strip() or None
        if expected != "read-current" and old not in {expected, commit}:
            raise ValueError("Source branch advanced concurrently")
        if old == commit:
            return
        path = self.ops / (_key(ref + str(old) + commit) + ".json")
        intent = {"ref": ref, "old": old, "new": commit, "done": False}
        _save(path, intent)
        self._apply_ref(path, intent)

    def recover_refs(self):
        for path in sorted(self.ops.glob("*.json")):
            intent = json.loads(path.read_bytes())
            if not intent["done"]:
                self._apply_ref(path, intent)

    def sync(self, purpose):
        """Commit exact allowlisted working bytes, including external adapter edits."""
        self.recover_refs()
        directory = self.directory()
        for name in self.files:
            path = directory / name
            if path.resolve() != path or not path.is_file():
                raise ValueError("Managed source is missing or redirected")
        self.run("add", "--", *self.files, cwd=directory)
        tree = self.run("write-tree", cwd=directory).decode().strip()
        parent = self.head()
        if parent and self.run("rev-parse", parent + "^{tree}").decode().strip() == tree:
            return parent
        # Enforce source-only trees even when a caller has edited the private index.
        names = self.run("ls-tree", "-r", "--name-only", "-z", tree).decode().split("\0")[:-1]
        if sorted(names) != self.files:
            raise ValueError("Git tree exceeds the task source allowlist")
        args = ["commit-tree", tree]
        if parent:
            args += ["-p", parent]
        commit = self.run(*args, data=(purpose[:1200] + "\n").encode()).decode().strip()
        if any((directory / n).read_bytes() != data for n, data in self.blobs(commit).items()):
            raise ValueError("Git transformed the source bytes; refuse commit publication")
        self.set_ref(self.state["branches"][self.active]["ref"], commit, expected=parent)
        return commit

    def blobs(self, commit):
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40,64}", commit):
            raise ValueError("Invalid source commit")
        entries = self.run("ls-tree", "-r", "-z", commit).split(b"\0")[:-1]
        objects = []
        for entry in entries:
            meta, name = entry.split(b"\t", 1)
            if not meta.startswith(b"100644 blob "):
                raise ValueError("Source commit contains a link or unsupported file mode")
            objects.append((name.decode(), meta.split()[2]))
        if sorted(n for n, _ in objects) != self.files:
            raise ValueError("Source commit differs from the task allowlist")
        raw = self.run("cat-file", "--batch", data=b"".join(oid + b"\n" for _, oid in objects))
        values, offset = {}, 0
        for name, expected in objects:
            line_end = raw.index(b"\n", offset)
            oid, kind, size = raw[offset:line_end].split()
            size = int(size)
            data = raw[line_end + 1 : line_end + 1 + size]
            header = b"blob " + str(size).encode() + b"\0"
            actual = (
                hashlib.sha1(header + data).hexdigest()
                if len(oid) == 40
                else hashlib.sha256(header + data).hexdigest()
            )
            if oid != expected or kind != b"blob" or len(data) != size or actual.encode() != expected:
                raise ValueError("Git blob identity mismatch")
            values[name] = data
            offset = line_end + size + 2
        return values

    def assert_clean(self, name):
        sources = self.blobs(self.head(name))
        directory = self.directory(name)
        if any((directory / n).read_bytes() != data for n, data in sources.items()):
            raise ValueError("Uncommitted changes in the selected worktree")

    def fork(self, operation, commit, *, purpose, diagnostic=False):
        """Create once, then activate. Replaying an assignment never resets its tip."""
        name = ("d-" if diagnostic else "b-") + _key(operation)
        branch = self.state["branches"].get(name)
        if branch:
            if branch["base"] != commit or branch["kind"] != ("diagnostic" if diagnostic else "working"):
                raise ValueError("Branch operation identity changed")
            if branch.get("closed"):
                raise ValueError("Closed diagnostic worktree cannot be reactivated")
        else:
            self.blobs(commit)
            self.assert_clean(self.active)
            branch = {
                "path": "worktrees/" + name,
                "ref": "refs/heads/" + name,
                "base": commit,
                "origin": self.active,
                "origin_commit": self.head(),
                "kind": "diagnostic" if diagnostic else "working",
                "purpose": purpose[:1200],
                "ready": False,
            }
            self.state["branches"][name] = branch
            self.save()  # Intent before Git worktree creation.
        if not branch["ready"]:
            target = self.directory(name)
            if (target / ".git").is_file():
                actual = self.run("symbolic-ref", "HEAD", cwd=target).decode().strip()
                if actual != branch["ref"] or self.head(name) != commit:
                    raise ValueError("Partially created worktree identity differs")
            else:
                if target.exists() or self.head(name):
                    raise ValueError("Incomplete worktree creation requires owner review")
                target.parent.mkdir(exist_ok=True)
                self.run("worktree", "add", "-b", name, str(target), commit)
            branch["ready"] = True
            self.save()
        self.activate(name, expected=branch["origin"])
        return name

    def activate(self, name, *, expected):
        if self.active == name:
            return
        branch = self.state["branches"][name]
        if not branch["ready"] or branch.get("closed") or self.active != expected:
            raise ValueError("Worktree selection changed during a pending transition")
        self.assert_clean(self.active)
        self.assert_clean(name)
        self.state["active"] = name
        self.save()

    def diagnostic(self, todo):
        name = "d-" + _key(todo)
        return self.state["branches"].get(name)

    def finish_diagnostic(self, todo):
        name = "d-" + _key(todo)
        branch = self.state["branches"][name]
        origin = branch["origin"]
        if self.head(origin) != branch["origin_commit"]:
            raise ValueError("Diagnostic origin changed while the experiment was isolated")
        self.assert_clean(origin)
        if self.active not in {name, origin}:
            raise ValueError("Another branch is active during diagnostic return")
        if self.active == name:
            self.assert_clean(name)
            self.state["active"] = origin
        branch["closed"] = True
        # Retain worktree until task archival; no removal races with durable HLS.
        self.save()

    def promote_diagnostic(self, todo):
        """Keep the measured bytes in place; retain the isolated origin unchanged."""
        name = 'd-' + _key(todo)
        branch = self.state['branches'][name]
        if self.active != name or branch.get('closed'):
            raise ValueError('Experimental promotion must target the active scoped worktree')
        if branch.get('promoted'):
            return
        if branch['kind'] != 'diagnostic' or self.head(branch['origin']) != branch['origin_commit']:
            raise ValueError('Experimental origin changed before promotion')
        self.assert_clean(name)
        branch.update(kind='working', promoted=True)
        self.save()

    def view(self):
        branches = list(self.state["branches"].items())
        return {
            "active": self.active,
            "commit": self.head(),
            "total_branches": len(branches),
            "branches": [
                {
                    "id": name,
                    "commit": self.head(name),
                    "kind": row["kind"],
                    "purpose": row["purpose"][:240],
                    "closed": bool(row.get("closed")),
                }
                for name, row in branches[-8:]
            ],
        }
