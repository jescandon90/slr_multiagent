import os
import pandas as pd
from datetime import datetime
from evidently import Dataset, DataDefinition, Report
from evidently.descriptors import Sentiment, TextLength, DeclineLLMEval
from evidently.ui.workspace import CloudWorkspace


class AnswerAgent:
    def __init__(self, project_name: str, api_token: str, org_id: str, output_dir: str = "reports"):
        """
        Evaluates LLM-generated answers using Evidently Cloud.
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # Connect to Evidently Cloud
        self.workspace = CloudWorkspace(token=api_token, url="https://app.evidently.cloud")
        try:
            self.project = self.workspace.get_project(project_name)
        except Exception:
            self.project = self.workspace.create_project(project_name, org_id=org_id)
            self.project.description = "Evaluation of AI answers using Evidently Cloud"
            self.project.save()

    def run(self, context):
        """
        Runs sentiment and quality evaluation on the generated answer.
        """
        question = context.get("query", "Unknown question")
        answer = context.get("answer", "")

        if not answer:
            print("[AnswerAgent] No answer found in context. Skipping evaluation.")
            return context

        print(f"[AnswerAgent] Evaluating answer for query: {question[:60]}...")

        data = pd.DataFrame([[question, answer]], columns=["question", "answer"])

        eval_dataset = Dataset.from_pandas(
            data,
            data_definition=DataDefinition(),
            descriptors=[
                Sentiment("answer", alias="Sentiment"),
                TextLength("answer", alias="Length"),
                DeclineLLMEval("answer", alias="Denials"),
            ],
        )

        report = Report(metrics=[eval_dataset])
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        local_html = os.path.join(self.output_dir, f"llm_eval_{timestamp}.html")
        report.save_html(local_html)

        print(f"[AnswerAgent] Evaluation saved locally: {local_html}")

        try:
            self.project.add_report(report)
            self.project.save()
            print(f"[AnswerAgent] Report pushed to Evidently Cloud: {self.project.name}")
        except Exception as e:
            print(f"[AnswerAgent] Could not push to Cloud: {e}")

        context["evaluation_report"] = local_html
        return context
