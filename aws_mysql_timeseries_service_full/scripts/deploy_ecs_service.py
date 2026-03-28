from __future__ import annotations

import argparse
import json

import boto3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Create or update ECS service')
    p.add_argument('--cluster', required=True)
    p.add_argument('--service', required=True)
    p.add_argument('--task-definition', required=True)
    p.add_argument('--subnets', nargs='+', required=True)
    p.add_argument('--security-groups', nargs='+', required=True)
    p.add_argument('--target-group-arn', required=True)
    p.add_argument('--container-name', required=True)
    p.add_argument('--container-port', type=int, default=8080)
    p.add_argument('--desired-count', type=int, default=2)
    p.add_argument('--region', default=None)
    return p.parse_args()


def service_exists(ecs, cluster: str, service_name: str) -> bool:
    response = ecs.describe_services(cluster=cluster, services=[service_name])
    return any(s.get('status') != 'INACTIVE' for s in response.get('services', []))


def main() -> None:
    args = parse_args()
    ecs = boto3.client('ecs', region_name=args.region)
    network_configuration = {'awsvpcConfiguration': {'subnets': args.subnets, 'securityGroups': args.security_groups, 'assignPublicIp': 'DISABLED'}}
    load_balancers = [{'targetGroupArn': args.target_group_arn, 'containerName': args.container_name, 'containerPort': args.container_port}]
    if service_exists(ecs, args.cluster, args.service):
        response = ecs.update_service(cluster=args.cluster, service=args.service, taskDefinition=args.task_definition, desiredCount=args.desired_count, forceNewDeployment=True)
        print(json.dumps({'action': 'updated', 'serviceArn': response['service']['serviceArn']}, indent=2))
    else:
        response = ecs.create_service(cluster=args.cluster, serviceName=args.service, taskDefinition=args.task_definition, desiredCount=args.desired_count, launchType='FARGATE', deploymentConfiguration={'maximumPercent': 200, 'minimumHealthyPercent': 50}, networkConfiguration=network_configuration, loadBalancers=load_balancers, healthCheckGracePeriodSeconds=30)
        print(json.dumps({'action': 'created', 'serviceArn': response['service']['serviceArn']}, indent=2))


if __name__ == '__main__':
    main()
