# CDK Python deployment stack

This CDK app provisions:
- ECR repository
- CloudWatch log group
- ECS Fargate cluster/service
- Application Load Balancer

## Quick start
```bash
cd cdk
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cdk synth
cdk deploy   -c vpc_id=vpc-xxxxxxxx   -c public_subnet_ids=subnet-a,subnet-b   -c private_subnet_ids=subnet-c,subnet-d
```
