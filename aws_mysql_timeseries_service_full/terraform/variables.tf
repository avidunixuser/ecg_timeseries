variable "aws_region" { type = string default = "us-west-2" }
variable "name_prefix" { type = string default = "ts-infer" }
variable "vpc_id" { type = string }
variable "public_subnet_ids" { type = list(string) }
variable "private_subnet_ids" { type = list(string) }
variable "container_port" { type = number default = 8080 }
variable "desired_count" { type = number default = 2 }
variable "cpu" { type = number default = 1024 }
variable "memory" { type = number default = 2048 }
variable "image_tag" { type = string default = "latest" }
variable "artifact_dir" { type = string default = "/app/artifacts" }
variable "model_threshold" { type = string default = "0.5" }
