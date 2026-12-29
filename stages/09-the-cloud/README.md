[ML Engineer from scratch](../../README.md)

# Stage 9: The cloud

*Level: Professional.* Running training and models on rented computers, with the right permissions and no surprises on the bill.

English · [Italiano](README.it.md)

## Lessons

- **44. [Cloud basics: permissions, networks, secrets and costs](44-cloud-basics/README.md)** (130 min): Before putting anything online you must know who can touch it, who can reach it and what it costs when nobody uses it. You build miniature versions of the permission check, a firewall, expiring links and a bill with real prices.
- **45. [Deploying to the cloud: containers, Kubernetes and Terraform](45-cloud-deploy/README.md)** (130 min): Where to run an AI app, how many copies you need and who puts them back up when they fall. You write miniature versions of Kubernetes' loop, an autoscaler and Terraform's plan, then see the real ones.
- **46. [ML platforms in the cloud: SageMaker, Azure ML and the model registry](46-ml-platforms-cloud/README.md)** (140 min): A GPU notebook left running costs 1,285 dollars a month. You rebuild on a small scale the four pieces of every platform, from the training job to the endpoint, and learn to choose the one that costs least.

## Project: Your service, on the cloud

Take the service of the previous module to the cloud: training on request, model registry and API, with a spending cap decided before starting.

About 14 hours. **Done when:**

- [ ] Training and API have separate roles, with only the permissions they need
- [ ] A new version goes online only after an approval, and going back takes one command
- [ ] You estimated the monthly cost, compared it with the real one and switched everything off at the end
