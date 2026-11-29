"""Small SMTP sender used for account verification and password reset codes."""

import os
import smtplib
import ssl
from email.message import EmailMessage


def is_email_delivery_configured() -> bool:
    return bool(
        os.getenv("SMTP_HOST", "smtp.gmail.com").strip()
        and os.getenv("SMTP_USERNAME", "").strip()
        and (os.getenv("SMTP_PASSWORD", "").strip() or os.getenv("GMAIL_APP_PASSWORD", "").strip())
    )


def send_otp_email(recipient: str, code: str, purpose: str) -> None:
    username = os.getenv("SMTP_USERNAME", "").strip()
    password = (os.getenv("SMTP_PASSWORD", "") or os.getenv("GMAIL_APP_PASSWORD", "")).strip().replace(" ", "")
    host = os.getenv("SMTP_HOST", "smtp.gmail.com").strip()
    port = int(os.getenv("SMTP_PORT", "587"))
    use_ssl = os.getenv("SMTP_USE_SSL", "0").strip().lower() in {"1", "true", "yes"}
    sender = os.getenv("MAIL_FROM", "").strip() or username

    if not username or not password:
        raise RuntimeError("Email delivery is not configured.")

    if purpose == "register":
        subject = "Verify your Pose Coach email"
        action = "verify your email address"
    else:
        subject = "Your Pose Coach password reset code"
        action = "reset your password"

    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = sender
    message["To"] = recipient
    message.set_content(
        f"Your Pose Coach code to {action} is: {code}\n\n"
        "This code expires in 10 minutes. If you did not request it, you can ignore this email."
    )

    context = ssl.create_default_context()
    if use_ssl:
        with smtplib.SMTP_SSL(host, port, timeout=15, context=context) as smtp:
            smtp.login(username, password)
            smtp.send_message(message)
    else:
        with smtplib.SMTP(host, port, timeout=15) as smtp:
            smtp.ehlo()
            smtp.starttls(context=context)
            smtp.ehlo()
            smtp.login(username, password)
            smtp.send_message(message)
