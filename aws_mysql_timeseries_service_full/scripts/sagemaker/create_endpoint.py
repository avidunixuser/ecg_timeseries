from __future__ import annotations

import argparse
import json

import boto3
from botocore.exceptions import ClientError


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Create or update SageMaker endpoint')
    p.add_argument('--model-name', required=True)
    p.add_argument('--endpoint-config-name', required=True)
    p.add_argument('--endpoint-name', required=True)
    p.add_argument('--instance-type', default='ml.m5.large')
    p.add_argument('--initial-instance-count', type=int, default=1)
    p.add_argument('--region', default=None)
    return p.parse_args()


def endpoint_exists(sm, endpoint_name: str) -> bool:
    try:
        sm.describe_endpoint(EndpointName=endpoint_name)
        return True
    except ClientError as exc:
        if exc.response.get('Error', {}).get('Code') == 'ValidationException':
            return False
        raise


def main() -> None:
    args = parse_args()
    sm = boto3.client('sagemaker', region_name=args.region)
    sm.create_endpoint_config(EndpointConfigName=args.endpoint_config_name, ProductionVariants=[{'VariantName': 'AllTraffic', 'ModelName': args.model_name, 'InitialInstanceCount': args.initial_instance_count, 'InstanceType': args.instance_type, 'InitialVariantWeight': 1.0}])
    if endpoint_exists(sm, args.endpoint_name):
        response = sm.update_endpoint(EndpointName=args.endpoint_name, EndpointConfigName=args.endpoint_config_name)
        action = 'updated'
    else:
        response = sm.create_endpoint(EndpointName=args.endpoint_name, EndpointConfigName=args.endpoint_config_name)
        action = 'created'
    print(json.dumps({'action': action, 'endpointArn': response['EndpointArn']}, indent=2))


if __name__ == '__main__':
    main()
