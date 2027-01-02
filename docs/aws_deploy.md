# AWS Deployment Guide (Cost-Conscious Reference)

This document outlines how to deploy the **Multi-Agent Research and Analytics Copilot** to AWS using managed, production-grade services.

## Recommended Architecture

| Component | Local (Docker Compose) | AWS Production |
|---|---|---|
| FastAPI Copilot API | `copilot-api` container | Amazon **ECS Fargate** (or **EKS** using `k8s/`) |
| Container Registry | Local image cache | Amazon **ECR** |
| PostgreSQL 16 | `copilot-postgres` | Amazon **RDS for PostgreSQL 16** (`db.t4g.micro` free-tier eligible) |
| Qdrant Vector DB | `copilot-qdrant` | **Qdrant Cloud** free tier (1 GB) or **ECS/EC2** with EBS volume |
| Secrets | Local `.env` | AWS **Secrets Manager** (`GEMINI_API_KEY`, `POSTGRES_RO_PASSWORD`) |
| CI/CD | GitHub Actions (`ci.yml`) | GitHub Actions OIDC → ECR push → ECS/EKS deploy |
| Observability | FastAPI logs + optional LangSmith | Amazon **CloudWatch Logs** + LangSmith |

## Quick Deployment Steps (ECR + ECS Fargate)

1. **Create ECR repository & push image:**
   ```bash
   aws ecr create-repository --repository-name multi-agent-copilot
   aws ecr get-login-password --region us-east-1 | \
     docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com
   docker build -f docker/Dockerfile -t multi-agent-copilot:latest .
   docker tag multi-agent-copilot:latest <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/multi-agent-copilot:latest
   docker push <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/multi-agent-copilot:latest
   ```

2. **Provision RDS PostgreSQL & seed schema:**
   - Run `scripts/run_etl.py` from a bastion/task pointing `POSTGRES_*` env vars to RDS.
   - Store only `POSTGRES_RO_USER` / `POSTGRES_RO_PASSWORD` in the API task's Secrets Manager entry.

3. **Create Qdrant collection & ingest 10-K filings:**
   - Run `scripts/run_ingest.py` pointing `QDRANT_HOST` / `QDRANT_PORT` to your Qdrant endpoint.

4. **Deploy API:**
   - ECS Fargate task definition: `0.5 vCPU`, `1 GB–2 GB RAM`, container port `8000`, health check `/health`, readiness check `/ready`.
   - Or apply Kubernetes manifests to EKS:
     ```bash
     kubectl apply -f k8s/namespace.yaml
     kubectl apply -f k8s/configmap.yaml
     # Create k8s secret from Secrets Manager or local copy (never commit)
     kubectl apply -f k8s/api-deployment.yaml
     kubectl apply -f k8s/api-service.yaml
     kubectl apply -f k8s/ingress.yaml
     ```

## Security Checklist
- Never store the read-write Postgres password in the API runtime container.
- Restrict RDS security group inbound TCP `5432` to the API VPC security group only.
- Use HTTPS via ACM + ALB/Ingress TLS termination.
- Rotate `GEMINI_API_KEY` and DB passwords in Secrets Manager.
