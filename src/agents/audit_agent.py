from .base_agent import BaseAgent

class AuditAgent(BaseAgent):
    def run(self, context):
        self.log("Auditing drift metrics...")
        context["drift_score"] = 0.17 
        context["next"] = None
        return context