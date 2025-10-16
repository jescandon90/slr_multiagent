class ControllerAgent:
    def __init__(self, name):
        self.name = name

    def run(self, state):
        print(f"[Controller] Starting orchestration...")
        print(f"[Controller] Raw incoming context: {state}")

        if "pdf_path" in state:
            print(f"[Controller] Found PDF path: {state['pdf_path']}")
            # Aquí agregamos una query inicial si no existe
            if "search_query" not in state:
                state["search_query"] = "summarize this document"
            state["next"] = "QueryAgent"
        elif "text" in state:
            print(f"[Controller] Found text input")
            if "search_query" not in state:
                state["search_query"] = state["text"]
            state["next"] = "QueryAgent"
        else:
            print("[Controller] No input key found in context")
            raise ValueError("ControllerAgent: Missing both 'pdf_path' and 'text'")

        return state