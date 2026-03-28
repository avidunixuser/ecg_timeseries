from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import boto3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Register ECS Fargate task definition')
    p.add_argument('--family', required=True)
    p.add_argument('--container-name', required=True)
    p.add_argument('--image', required=True)
    p.add_argument('--execution-role-arn', required=True)
    p.add_argument('--task-role-arn', required=True)
    p.add_argument('--cpu', required=True)
    p.add_argument('--memory', required=True)
    p.add_argument('--container-port', type=int, default=8080)
    p.add_argument('--env-json', required=True)
    p.add_argument('--template', default=None)
    p.add_argument('--region', default=None)
    return p.parse_args()


def build_from_template(args: argparse.Namespace, environment: list[dict[str, str]], region_name: str) -> Dict[str, Any]:
    template_text = Path(args.template).read_text(encoding='utf-8')
    subs = {
        '__FAMILY__': args.family,
        '__CPU__': str(args.cpu),
        '__MEMORY__': str(args.memory),
        '__EXECUTION_ROLE_ARN__': args.execution_role_arn,
        '__TASK_ROLE_ARN__': args.task_role_arn,
        '__CONTAINER_NAME__': args.container_name,
        '__IMAGE__': args.image,
        '__AWS_REGION__': region_name,
        '__CONTAINER_PORT__': str(args.container_port),
        '__ENVIRONMENT__': json.dumps(environment),
    }
    for key, value in subs.items():
        template_text = template_text.replace(key, value)
    return json.loads(template_text)


def build_inline(args: argparse.Namespace, environment: list[dict[str, str]], region_name: str) -> Dict[str, Any]:
    return {
        'family': args.family,
        'networkMode': 'awsvpc',
        'requiresCompatibilities': ['FARGATE'],
        'cpu': str(args.cpu),
        'memory': str(args.memory),
        'executionRoleArn': args.execution_role_arn,
        'taskRoleArn': args.task_role_arn,
        'containerDefinitions': [
            {
                'name': args.container_name,
                'image': args.image,
                'essential': True,
                'portMappings': [{'containerPort': args.container_port, 'protocol': 'tcp'}],
                'environment': environment,
                'logConfiguration': {
                    'logDriver': 'awslogs',
                    'options': {
                        'awslogs-group': f'/ecs/{args.family}',
                        'awslogs-region': region_name,
                        'awslogs-stream-prefix': 'ecs',
                    },
                },
            }
        ],
    }


def main() -> None:
    args = parse_args()
    ecs = boto3.client('ecs', region_name=args.region)
    environment = json.loads(Path(args.env_json).read_text(encoding='utf-8'))
    region_name = ecs.meta.region_name or args.region or 'us-west-2'
    payload = build_from_template(args, environment, region_name) if args.template else build_inline(args, environment, region_name)
    response = ecs.register_task_definition(**payload)
    print(json.dumps({'taskDefinitionArn': response['taskDefinition']['taskDefinitionArn']}, indent=2))


if __name__ == '__main__':
    main()
