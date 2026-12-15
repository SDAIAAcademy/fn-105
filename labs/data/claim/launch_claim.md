# The launch claim

An integrator proposes to the after-sales service of a home-appliance retailer (the case organisation) an agent
built on **Llama 3.1 405B**, an open-weight model, to handle the back-office work of the service desk: read a
request, look things up in the internal systems, update a record, message a colleague. Its proposal quotes the
model's launch announcement:

> "Llama 3.1 405B is the first openly available model that rivals the top AI models when it comes to
> state-of-the-art capabilities in general knowledge, steerability, math, tool use, and multilingual
> translation."

Source: Meta, "Introducing Llama 3.1: Our most capable models to date", 23 July 2024.
https://ai.meta.com/blog/meta-llama-3-1/

The model card (`model_card.md`) gives the numbers behind the announcement. A published agent result
(`agent_result.md`) measured the same model as an agent on work tasks, and its per-task logs are public
(`task_logs.csv`). The head of after-sales asks one question: does the evidence support using this model as an agent on
the after-sales service's desk?
