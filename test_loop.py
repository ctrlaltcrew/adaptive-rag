from typing import TypedDict
from langgraph.graph import StateGraph, END

# Define the state
class AgentState(TypedDict):
    iterations: int

# Define the node that just increments the counter
def my_node(state: AgentState):
    iterations = state.get("iterations", 0) + 1
    print(f"--- Iteration {iterations} ---")
    return {"iterations": iterations}

# Define the conditional edge that stops the loop
def should_continue(state: AgentState):
    if state["iterations"] >= 3:
        return "end"  # Stop after 3 iterations
    else:
        return "continue" # Keep going

# Build the graph
workflow = StateGraph(AgentState)
workflow.add_node("test_node", my_node)
workflow.add_conditional_edges(
    "test_node",
    should_continue,
    {
        "continue": "test_node",
        "end": END,
    },
)
workflow.set_entry_point("test_node")
app = workflow.compile()

print("--- Starting Loop Test ---")
app.invoke({"iterations": 0})
print("--- Loop Finished Successfully ---")