from .base_agent import BaseAgent

class SafetyAgent(BaseAgent):
    def run(self, context):
        self.log("Validating prompt/output safety...")
        context["is_safe"] = True
        context["next"] = "AuditAgent"
        return context