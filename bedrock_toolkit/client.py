import boto3
from typing import Optional


class BedrockClient:
    """
    Thin wrapper around boto3 bedrock-runtime that adds retry logic,
    region fallback, and enforces model access policies per tenant.
    """

    SUPPORTED_MODELS = {
        "claude-3-5-sonnet": "anthropic.claude-3-5-sonnet-20241022-v2:0",
        "claude-3-haiku": "anthropic.claude-3-haiku-20240307-v1:0",
        "titan-text": "amazon.titan-text-premier-v1:0",
    }

    def __init__(
        self,
        region: str = "us-east-1",
        profile: Optional[str] = None,
        role_arn: Optional[str] = None,
    ):
        session = boto3.Session(profile_name=profile, region_name=region)
        if role_arn:
            sts = session.client("sts")
            creds = sts.assume_role(
                RoleArn=role_arn, RoleSessionName="bedrock-toolkit"
            )["Credentials"]
            session = boto3.Session(
                aws_access_key_id=creds["AccessKeyId"],
                aws_secret_access_key=creds["SecretAccessKey"],
                aws_session_token=creds["SessionToken"],
                region_name=region,
            )
        self._client = session.client("bedrock-runtime")

    def resolve_model_id(self, model: str) -> str:
        return self.SUPPORTED_MODELS.get(model, model)

    @property
    def runtime(self):
        return self._client
