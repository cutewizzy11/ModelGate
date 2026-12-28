"""List what a pickle imports and draft an allow list for a person to review.

Nothing here approves anything. Importing a name runs its module's code, and the deny list cannot
know every module that is dangerous, so each name is a decision for whoever owns the model. The draft
file keeps the names under "review", a key load_policy() rejects, until a person moves them to "allow".
"""
from .policy import classify

_ORDER = {"never": 0, "review": 1, "allowed": 2}


def _plain(module, name):
    """A module and name that can be written as one unambiguous 'module:name' allow entry."""
    # ASCII only: a look-alike letter from another alphabet must not pass a reviewer as a familiar name
    return (module + name).isascii() and all(p.isidentifier() for p in module.split(".")) and name.isidentifier()


def review(reports, allow):
    """One entry per distinct import: {module, name, status, reason, files}.

    status is "allowed" (already on the allow list), "review" (a person could add it) or "never"
    (dangerous, or something the allow list cannot or should not approve).
    """
    entries = {}
    for report in reports:
        for module, name in report.imports:
            entry = entries.get((module, name))
            if entry is None:
                severity, reason = classify(module, name, allow)
                if severity == "ok":
                    status = "allowed"
                elif (severity == "suspicious" and _plain(module, name)
                      and classify(module, name, {module: {name}})[0] == "ok"):
                    status = "review"
                else:
                    status = "never"
                    if not _plain(module, name) and severity == "suspicious":
                        reason = "not a plain module and name, so it is not offered for the allow list"
                entry = entries[module, name] = {"module": module, "name": name, "status": status,
                                                 "reason": reason, "files": []}
            entry["files"].append(report.source)
    return sorted(entries.values(), key=lambda e: (_ORDER[e["status"]], e["module"], e["name"]))


def draft(entries):
    """A policy file that approves nothing: load_policy() refuses it until a person has edited it."""
    return {"allow": [], "review": sorted(f"{e['module']}:{e['name']}" for e in entries if e["status"] == "review")}
