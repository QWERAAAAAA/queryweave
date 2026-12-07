# 公开数据源与许可

本项目为实习练手用途（非商业），引入以下公开资源：

| 资源 | 用途 | 来源 | 许可 |
| --- | --- | --- | --- |
| Tobi-Bueck/customer-support-tickets | 工单类型/队列/优先级分布、流程目录推导、RAG 语料 | https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets | 见数据集页面声明，非商业研究使用 |
| Bitext Customer Support LLM Chatbot Training Dataset | 真实客服话术与意图标签、评测集 | https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset | CC BY-NC-SA 4.0（非商业） |
| Wikipedia: ITIL / Incident management (ITIL) / IT service management | 公开流程规范文字依据 | https://en.wikipedia.org/wiki/ITIL | CC BY-SA 4.0，署名 Wikipedia 贡献者 |

数据由 `scripts/fetch_public_data.py` 通过 Hugging Face datasets-server 与 Wikipedia REST API 下载，
经 `nanobot/customer_service/playbook.py` 推导为 `service_playbook.json`、评测集与知识库文档。
