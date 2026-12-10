# AWS setup (guardrails first)

Do these in order. Nothing paid is called until step 1 is done.
Region for everything: **eu-north-1 (Stockholm)**, the EU region that offers `g6.xlarge`
(only in eu-north-1a and eu-north-1b). Quotas, key pairs, security groups and AMI IDs are per
region, so check the region selector (top right) before every step.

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

Training stays local. The GPU is only for **measured serving** in Milestone 4: a few hours of
vLLM load testing on one `g6.xlarge` (NVIDIA L4, 24 GB). Requesting quota costs nothing and
starts nothing.

1. EC2 → Instance types → search `g6.xlarge` → confirm it is offered in **eu-north-1** (a and b).
2. Service Quotas → AWS services → **Amazon EC2** → **"Running On-Demand G and VT instances"** →
   Request increase at account level → **4** (the unit is vCPUs; one g6.xlarge = 4).
3. Reason: "Benchmarking LLM inference (vLLM) on one L4 instance for a few hours for a personal
   learning project. Budget alerts are configured."

If the page refuses (Free plan accounts may be limited) or the request is denied, write down the
exact message in Account facts.

## 3. S3 bucket (5 min)

S3 → Create bucket.

- Name: `supportpilot-<something-unique>` (names are global). Region eu-north-1.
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
aws configure --profile supportpilot   # paste the keys; region eu-north-1; output json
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
Step 0 results go in the "Account facts" section below.

## Account facts

- Credits: 120$
- Account plan: Paid
- Budgets: 12/2/2026
- GPU quota (G and VT, 4 vCPUs): eu-north-1, approved (confirmed 2026-12-10)
