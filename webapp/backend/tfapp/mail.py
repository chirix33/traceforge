"""The reviewer email. Fixed wording: nothing a visitor types goes in, apart from the recipient."""

from __future__ import annotations

import json
import smtplib
import ssl
import urllib.request
from email.message import EmailMessage

from . import config


def send_review(to: str, link: str, questions: int, expires: str) -> None:
    if any(c in to for c in "\r\n,;<> "):
        raise ValueError("bad address")
    msg = EmailMessage()
    msg["Subject"] = "TraceForge: a review packet is waiting for you"
    msg["From"], msg["To"] = config.SMTP["FROM"], to
    msg.set_content(
        f"Hello,\n\nYou were named as the expert reviewer for a TraceForge question set ({questions} questions).\n\n"
        f"Open your review:\n{link}\n\nThe link works until {expires}. It shows private reference answers, "
        "so please do not forward it.\nIf you were not expecting this, you can ignore it.\n\nTraceForge\n"
    )
    if config.SMTP["HOST"] == "smtp.resend.com":
        _resend(msg)
        return
    port = int(config.SMTP["PORT"] or 587)
    ctx = ssl.create_default_context()
    if port == 465:
        server: smtplib.SMTP = smtplib.SMTP_SSL(config.SMTP["HOST"], port, timeout=20, context=ctx)
    else:
        server = smtplib.SMTP(config.SMTP["HOST"], port, timeout=20)
    with server as s:
        if port != 465:
            s.starttls(context=ctx)
        if config.SMTP["USER"]:
            s.login(config.SMTP["USER"], config.SMTP["PASSWORD"])
        s.send_message(msg)


def _resend(msg: EmailMessage) -> None:
    """Resend's HTTPS API, with the same key as its SMTP password: some hosts block SMTP ports."""
    body = {"from": str(msg["From"]), "to": [str(msg["To"])], "subject": str(msg["Subject"]), "text": msg.get_content()}
    request = urllib.request.Request(
        "https://api.resend.com/emails", data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Bearer {config.SMTP['PASSWORD']}", "Content-Type": "application/json", "User-Agent": "traceforge"},
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        response.read()
