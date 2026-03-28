from __future__ import annotations

import argparse
import json

import boto3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Create SageMaker model')
    p.add_argument('--model-name', required=True)
    p.add_argument('--execution-role-arn', required=True)
    p.add_argument('--image-uri', required=True)
    p.add_argument('--model-data-url', required=True)
    p.add_argument('--region', default=None)
    p.add_argument('--env-json', default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    sm = boto3.client('sagemaker', region_name=args.region)
    environment = json.loads(args.env_json) if args.env_json else {}
    response = sm.create_model(ModelName=args.model_name, ExecutionRoleArn=args.execution_role_arn, PrimaryContainer={'Image': args.image_uri, 'ModelDataUrl': args.model_data_url, 'Environment': environment})
    print(json.dumps({'modelArn': response['ModelArn']}, indent=2))


if __name__ == '__main__':
    main()
