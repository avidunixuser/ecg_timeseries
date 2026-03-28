from __future__ import annotations

import argparse
import json

import boto3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Launch SageMaker training job')
    p.add_argument('--job-name', required=True)
    p.add_argument('--role-arn', required=True)
    p.add_argument('--image-uri', required=True)
    p.add_argument('--instance-type', default='ml.g4dn.xlarge')
    p.add_argument('--instance-count', type=int, default=1)
    p.add_argument('--volume-size-gb', type=int, default=50)
    p.add_argument('--max-runtime-seconds', type=int, default=86400)
    p.add_argument('--source-dir-s3', required=True)
    p.add_argument('--output-s3', required=True)
    p.add_argument('--region', default=None)
    p.add_argument('--env-json', default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    sm = boto3.client('sagemaker', region_name=args.region)
    environment = json.loads(args.env_json) if args.env_json else {}
    response = sm.create_training_job(
        TrainingJobName=args.job_name,
        RoleArn=args.role_arn,
        AlgorithmSpecification={'TrainingImage': args.image_uri, 'TrainingInputMode': 'File'},
        OutputDataConfig={'S3OutputPath': args.output_s3},
        ResourceConfig={'InstanceType': args.instance_type, 'InstanceCount': args.instance_count, 'VolumeSizeInGB': args.volume_size_gb},
        StoppingCondition={'MaxRuntimeInSeconds': args.max_runtime_seconds},
        InputDataConfig=[{'ChannelName': 'code', 'DataSource': {'S3DataSource': {'S3DataType': 'S3Prefix', 'S3Uri': args.source_dir_s3, 'S3DataDistributionType': 'FullyReplicated'}}, 'InputMode': 'File'}],
        Environment=environment,
    )
    print(json.dumps({'trainingJobArn': response['TrainingJobArn']}, indent=2))


if __name__ == '__main__':
    main()
