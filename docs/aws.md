# AWS setup (guardrails first)

Do these in order. Nothing paid is called until step 1 is done.
Region for everything: **eu-central-1 (Frankfurt)**.

## 0. Check your credits (2 min)

Billing and Cost Management → **Credits**. Write down the amount and the **expiry date** of each
credit. Note whether the account is on the **Free plan** or the **Paid plan** (Billing → Account
plan): the Free plan limits some services, which may block GPU instances later.

## 1. Budgets: $2 / $5 / $10 alerts (5 min)

Billing and Cost Management → Budgets → Create budget → *Customize* → *Cost budget*.

- Name `supportpilot-monthly`, period Monthly, recurring, fixed amount **$10**.
- **Advanced options → uncheck "Credits"** (and "Refunds"). Otherwise credits cancel out the cost
  and the alerts never fire while credits last. We want to see real usage.
- Alerts, all on **Actual** cost, to your email:
  - threshold **20%** ($2)
  - threshold **50%** ($5)
  - threshold **100%** ($10)

## 2. Request GPU quota now (3 min, approval can take days)

This does not start anything or cost anything. It only lets us launch a GPU later if we decide to.

Service Quotas → AWS services → **Amazon EC2** → search
**"Running On-Demand G and VT instances"** → Request increase → **4** vCPUs (one g5.xlarge or
g6.xlarge). Do the same for **"All G and VT Spot Instance Requests"** → 4.
Reason: "Fine-tuning small open-weight language models for a personal learning project."

If the page refuses or the request is denied, write down the message. That is useful to know.

## 3. S3 bucket (5 min)

S3 → Create bucket.

- Name: `supportpilot-<something-unique>` (names are global). Region eu-central-1.
- **Block all public access: on** (the default). Versioning off. Default encryption SSE-S3.

## 4. IAM user with least privilege (10 min)

1. Open `infra/iam-policy.json`, replace both `BUCKET_NAME` with your bucket name (local edit only).
2. IAM → Policies → Create policy → JSON → paste it → name `supportpilot-dev-policy`.
3. IAM → Users → Create user `supportpilot-dev`, **no console access**, attach only
   `supportpilot-dev-policy`.
4. The user → Security credentials → Create access key → "Command Line Interface". Copy both keys.
   **Never put them in the repo, a chat, or a screenshot.**

Your root account should have MFA on (IAM → Dashboard shows a warning if it doesn't).

## 5. AWS CLI in WSL (10 min)

```bash
curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o awscliv2.zip
unzip awscliv2.zip && sudo ./aws/install && rm -rf aws awscliv2.zip
aws --version
aws configure --profile supportpilot   # paste the keys; region eu-central-1; output json
```

Put the bucket name in your shell profile (`~/.bashrc`), not in the repo:

```bash
export SUPPORTPILOT_BUCKET=supportpilot-<something-unique>
export AWS_PROFILE=supportpilot
```

## 6. Verify

```bash
aws sts get-caller-identity --profile supportpilot     # shows user/supportpilot-dev
aws s3 ls "s3://$SUPPORTPILOT_BUCKET" --profile supportpilot   # empty output, no error
aws s3 ls --profile supportpilot                       # AccessDenied: correct, least privilege
```

Budgets are checked from the console (the dev user is not allowed to read budgets, on purpose).
Step 0 and step 2 results go in the "Account facts" section below.

## Account facts

- Credits: _amount, expiry_
- Account plan: _Free / Paid_
- GPU quota request: _submitted on, status_
