#!/usr/bin/env python3
import aws_cdk as cdk
from app_stack import TimeseriesServiceStack

app = cdk.App()
TimeseriesServiceStack(app, 'TimeseriesServiceStack')
app.synth()
