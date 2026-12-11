# n8n Automation, Gmail Delivery, and IMAP Verification Setup

## 1. Import the n8n Workflow

1. Open your **n8n** workspace (n8n Cloud or self-hosted n8n reachable from Google Colab / localhost).
2. Go to **Workflows → Import from File** and select:
   `n8n/study_material_workflow.json`
3. The imported workflow contains these connected stages:
   - **Webhook Trigger** (`POST /webhook/study-material`)
   - **Validate Payload** + **Is Payload Approved?** (rejects any non-`APPROVED` payload with HTTP `400`)
   - **Format Approved Output** (builds subject `[Study Material & Quiz] <topic> [Run-ID: <run_id>]` plus plain-text & HTML body)
   - **Record Execution** (stores structured execution audit entry in workflow static data)
   - **Send Email** (`n8n-nodes-base.emailSend`)
   - **Respond to Webhook** (returns JSON `{ status: "EMAIL_SENT", run_id, recipient, subject, logged_at }`)

## 2. Configure Gmail SMTP Credentials in n8n

1. In your Google Account, enable **2-Step Verification** and create a **Gmail App Password** (16 characters).
2. In n8n, open the **Send Email** node → **Credential to connect with** → **Create New SMTP Credential**:
   - **Host**: `smtp.gmail.com`
   - **Port**: `465` (with **SSL/TLS** enabled) or `587` (STARTTLS)
   - **User**: your Gmail address
   - **Password**: your 16-character Gmail App Password
3. Activate the workflow (toggle **Active** ON) and copy the **Production Webhook URL** into `.env` (or Colab Secrets) as `N8N_WEBHOOK_URL`.

## 3. Configure Environment Variables (`.env` or Colab Secrets)

```env
N8N_WEBHOOK_URL=https://your-n8n-instance/webhook/study-material
EMAIL_RECIPIENT=recipient_inbox@gmail.com
SMTP_HOST=smtp.gmail.com
SMTP_PORT=465
SMTP_USER=sender_email@gmail.com
SMTP_PASSWORD=your_16_char_app_password
IMAP_HOST=imap.gmail.com
IMAP_PORT=993
IMAP_USER=recipient_inbox@gmail.com
IMAP_PASSWORD=recipient_16_char_app_password
IMAP_FOLDER=INBOX
```

> Make sure **IMAP** is enabled in the recipient Gmail account settings (`Settings → Forwarding and POP/IMAP`).

## 4. Verify Live Delivery End-to-End

Run the live verification check when all environment variables above are configured:

```bash
RUN_LIVE_EMAIL_TESTS=1 pytest tests/test_n8n_email.py -v
```

Or run the CLI script:

```bash
python examples/run_phase5_n8n_email.py --transport n8n --recipient recipient_inbox@gmail.com
```
