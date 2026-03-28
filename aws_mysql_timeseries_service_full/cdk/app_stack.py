from __future__ import annotations

from aws_cdk import CfnOutput, Stack
from aws_cdk import aws_ec2 as ec2
from aws_cdk import aws_ecs as ecs
from aws_cdk import aws_ecr as ecr
from aws_cdk import aws_elasticloadbalancingv2 as elbv2
from aws_cdk import aws_iam as iam
from aws_cdk import aws_logs as logs
from constructs import Construct


class TimeseriesServiceStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        name_prefix = self.node.try_get_context('name_prefix') or 'ts-infer'
        vpc_id = self.node.try_get_context('vpc_id')
        public_subnet_ids = (self.node.try_get_context('public_subnet_ids') or '').split(',')
        private_subnet_ids = (self.node.try_get_context('private_subnet_ids') or '').split(',')
        container_port = int(self.node.try_get_context('container_port') or 8080)
        desired_count = int(self.node.try_get_context('desired_count') or 2)

        if not vpc_id:
            raise ValueError('Context variable vpc_id is required')
        if not all(public_subnet_ids) or not all(private_subnet_ids):
            raise ValueError('Context variables public_subnet_ids and private_subnet_ids are required')

        vpc = ec2.Vpc.from_vpc_attributes(
            self,
            'ImportedVpc',
            vpc_id=vpc_id,
            availability_zones=self.availability_zones,
            public_subnet_ids=public_subnet_ids,
            private_subnet_ids=private_subnet_ids,
        )

        repo = ecr.Repository(self, 'Repository', repository_name=name_prefix, empty_on_delete=True)
        log_group = logs.LogGroup(self, 'LogGroup', log_group_name=f'/ecs/{name_prefix}')

        cluster = ecs.Cluster(self, 'Cluster', cluster_name=f'{name_prefix}-cluster', vpc=vpc)

        task_exec_role = iam.Role(
            self,
            'TaskExecRole',
            assumed_by=iam.ServicePrincipal('ecs-tasks.amazonaws.com'),
            managed_policies=[iam.ManagedPolicy.from_aws_managed_policy_name('service-role/AmazonECSTaskExecutionRolePolicy')],
        )
        task_role = iam.Role(self, 'TaskRole', assumed_by=iam.ServicePrincipal('ecs-tasks.amazonaws.com'))

        task_def = ecs.FargateTaskDefinition(
            self,
            'TaskDef',
            family=f'{name_prefix}-task',
            cpu=1024,
            memory_limit_mib=2048,
            execution_role=task_exec_role,
            task_role=task_role,
        )

        container = task_def.add_container(
            'Container',
            image=ecs.ContainerImage.from_ecr_repository(repo, 'latest'),
            logging=ecs.LogDrivers.aws_logs(stream_prefix='ecs', log_group=log_group),
            environment={'ARTIFACT_DIR': '/app/artifacts', 'MODEL_THRESHOLD': '0.5'},
        )
        container.add_port_mappings(ecs.PortMapping(container_port=container_port))

        alb_sg = ec2.SecurityGroup(self, 'AlbSg', vpc=vpc, description='ALB SG')
        alb_sg.add_ingress_rule(ec2.Peer.any_ipv4(), ec2.Port.tcp(80))

        svc_sg = ec2.SecurityGroup(self, 'SvcSg', vpc=vpc, description='Service SG')
        svc_sg.add_ingress_rule(alb_sg, ec2.Port.tcp(container_port))

        alb = elbv2.ApplicationLoadBalancer(
            self,
            'Alb',
            load_balancer_name=f'{name_prefix}-alb',
            vpc=vpc,
            internet_facing=True,
            security_group=alb_sg,
            vpc_subnets=ec2.SubnetSelection(subnets=[ec2.Subnet.from_subnet_id(self, f'PubSubnet{i}', subnet_id) for i, subnet_id in enumerate(public_subnet_ids)]),
        )

        listener = alb.add_listener('HttpListener', port=80, open=True)

        service = ecs.FargateService(
            self,
            'Service',
            cluster=cluster,
            task_definition=task_def,
            desired_count=desired_count,
            security_groups=[svc_sg],
            assign_public_ip=False,
            vpc_subnets=ec2.SubnetSelection(subnets=[ec2.Subnet.from_subnet_id(self, f'PrivSubnet{i}', subnet_id) for i, subnet_id in enumerate(private_subnet_ids)]),
        )

        listener.add_targets(
            'EcsTargets',
            port=container_port,
            targets=[service],
            health_check=elbv2.HealthCheck(path='/health', healthy_http_codes='200'),
        )

        CfnOutput(self, 'RepositoryUri', value=repo.repository_uri)
        CfnOutput(self, 'AlbDnsName', value=alb.load_balancer_dns_name)
        CfnOutput(self, 'ClusterName', value=cluster.cluster_name)
        CfnOutput(self, 'ServiceName', value=service.service_name)
