# Amazon Bedrock setup

Cognito calls Bedrock's ConverseStream API. Defaults:

| Setting | Default |
|---|---|
| `COGNITO_BEDROCK_REGION` | `ap-south-1` (Mumbai) |
| `COGNITO_BEDROCK_MODEL_ID` | `in.anthropic.claude-haiku-4-5-20251001-v1:0` (India geo inference profile) |

Claude Haiku 4.5 cannot be called by its bare model id on demand. It needs a geo or global
inference profile. The `in.` profile keeps requests within India's regions.

To use Amazon Nova Lite instead, set `COGNITO_BEDROCK_MODEL_ID=apac.amazon.nova-lite-v1:0`.
No code changes are needed, because the Converse API is the same for every model.

## 1. Model access

Open the Bedrock console in `ap-south-1` → Model catalog → Claude Haiku 4.5. Confirm you can
use it, for example by sending one message in the playground. Some providers ask for a one-time
use-case form the first time you use them.

## 2. IAM policy (least privilege)

Attach this to the IAM user you develop with, and later to the EC2 instance role.
`ACCOUNT_ID` is your 12-digit account id.

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "InvokeThroughInferenceProfile",
      "Effect": "Allow",
      "Action": ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
      "Resource": [
        "arn:aws:bedrock:ap-south-1:ACCOUNT_ID:inference-profile/in.anthropic.claude-haiku-4-5-20251001-v1:0",
        "arn:aws:bedrock:*::foundation-model/anthropic.claude-haiku-4-5-20251001-v1:0"
      ]
    }
  ]
}
```

The foundation-model ARN uses `*` for the region because the profile can route a request to any
region in its geography. ConverseStream is authorised by `bedrock:InvokeModelWithResponseStream`.

## 3. Credentials

Locally, use `aws configure --profile cognito` and then `set AWS_PROFILE=cognito` on Windows
(`export` on macOS/Linux). On EC2, use the instance role; never put keys in `.env`.
The API starts without credentials, and `/ask` then answers with an `error` event.

## 4. Cost guardrails

Before the first call, create an AWS Budget with an email alert at a low threshold.
Each `/ask` sends at most ~1,100 tokens of sources plus the prompt, and asks for at most
512 output tokens (`COGNITO_MAX_OUTPUT_TOKENS`). Repeated questions are answered from
the cache without a model call. Token counts for every call are logged as
`ask user=… model=… in=… out=…`.
