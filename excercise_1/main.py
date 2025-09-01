import re
import os
from typing import Dict, List, Any, Optional, Callable, Tuple
from dataclasses import dataclass
import traceback
from datetime import datetime
import math

try:
    import litellm
except ImportError:
    print("Installing litellm...")
    os.system("pip install litellm")
    import litellm

@dataclass
class ToolResult:
    success: bool
    result: Any
    error: Optional[str] = None

class ReActAgent:
    def __init__(self, model="gpt-3.5-turbo"):
        self.model = model
        self.tools = self._initialize_tools()
        self.conversation_history = []
        self.max_iterations = 5

    def _initialize_tools(self) -> Dict[str, Callable]:
        """Initialize available tools for the agent"""
        return {
            "calculator": self._calculator_tool,
            "web_search": self._web_search_tool,
            "file_read": self._file_read_tool,
            "file_write": self._file_write_tool,
            "weather": self._weather_tool,
            "current_time": self._current_time_tool,
            "list_files": self._list_files_tool
        }

    def _calculator_tool(self, expression: str) -> ToolResult:
        """Evaluate mathematical expressions safely"""
        try:
            # Replace common mathematical functions
            safe_expression = expression.replace("^", "**")

            # Only allow safe mathematical operations
            allowed_chars = set("0123456789+-*/().** ")
            allowed_names = {
                "abs": abs,
                "round": round,
                "min": min,
                "max": max,
                "sum": sum,
                "pow": pow,
                "sqrt": math.sqrt,
                "sin": math.sin,
                "cos": math.cos,
                "tan": math.tan,
                "log": math.log,
                "pi": math.pi,
                "e": math.e
            }

            # Simple safety check
            if all(c in allowed_chars or c.isalpha() for c in safe_expression):
                result = eval(safe_expression, {"__builtins__": {}}, allowed_names)
                return ToolResult(success=True, result=str(result))
            else:
                return ToolResult(success=False, result=None, error="Invalid characters in expression")

        except Exception as e:
            return ToolResult(success=False, result=None, error=f"Calculation error: {str(e)}")

    def _web_search_tool(self, query: str) -> ToolResult:
        """Simple web search using a free API or mock implementation"""
        try:
            # Mock web search - in a real implementation, you'd use a search API
            mock_results = [
                f"Search result 1 for '{query}': This is a mock search result.",
                f"Search result 2 for '{query}': Another relevant result for your query.",
                f"Search result 3 for '{query}': Final mock result with information about {query}."
            ]
            return ToolResult(success=True, result="\n".join(mock_results))
        except Exception as e:
            return ToolResult(success=False, result=None, error=f"Search error: {str(e)}")

    def _file_read_tool(self, filepath: str) -> ToolResult:
        """Read content from a file"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            return ToolResult(success=True, result=content)
        except Exception as e:
            return ToolResult(success=False, result=None, error=f"File read error: {str(e)}")

    def _file_write_tool(self, filepath: str, content: str) -> ToolResult:
        """Write content to a file"""
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            return ToolResult(success=True, result=f"Successfully wrote to {filepath}")
        except Exception as e:
            return ToolResult(success=False, result=None, error=f"File write error: {str(e)}")

    def _weather_tool(self, location: str) -> ToolResult:
        """Get weather information (mock implementation)"""
        try:
            # Mock weather data - in a real implementation, use a weather API
            mock_weather = {
                "location": location,
                "temperature": "22°C",
                "condition": "Partly cloudy",
                "humidity": "65%",
                "wind": "10 km/h"
            }
            weather_text = f"Weather in {location}: {mock_weather['temperature']}, {mock_weather['condition']}, Humidity: {mock_weather['humidity']}, Wind: {mock_weather['wind']}"
            return ToolResult(success=True, result=weather_text)
        except Exception as e:
            return ToolResult(success=False, result=None, error=f"Weather error: {str(e)}")

    def _current_time_tool(self) -> ToolResult:
        """Get current date and time"""
        try:
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            return ToolResult(success=True, result=f"Current time: {current_time}")
        except Exception as e:
            return ToolResult(success=False, result=None, error=f"Time error: {str(e)}")

    def _list_files_tool(self, directory: str = ".") -> ToolResult:
        """List files in a directory"""
        try:
            files = os.listdir(directory)
            files_list = "\n".join(f"- {f}" for f in files)
            return ToolResult(success=True, result=f"Files in {directory}:\n{files_list}")
        except Exception as e:
            return ToolResult(success=False, result=None, error=f"Directory listing error: {str(e)}")

    def _get_available_tools_description(self) -> str:
        """Return description of available tools"""
        descriptions = {
            "calculator": "Evaluate mathematical expressions (e.g., calculator('2 + 2 * 3'))",
            "web_search": "Search the web for information (e.g., web_search('Python programming'))",
            "file_read": "Read content from a file (e.g., file_read('document.txt'))",
            "file_write": "Write content to a file (e.g., file_write('output.txt', 'content'))",
            "weather": "Get weather information for a location (e.g., weather('New York'))",
            "current_time": "Get current date and time (e.g., current_time())",
            "list_files": "List files in a directory (e.g., list_files('.') or list_files('/path/to/dir'))"
        }

        tools_desc = "Available tools:\n"
        for tool_name, desc in descriptions.items():
            tools_desc += f"- {tool_name}: {desc}\n"
        return tools_desc

    def _call_llm(self, messages: List[Dict[str, str]]) -> str:
        """Call LiteLLM API"""
        try:
            response = litellm.completion(
                model=self.model,
                messages=messages,
                temperature=0.1,
                max_tokens=1000
            )
            return response.choices[0].message.content
        except Exception as e:
            # Fallback to a simple response if LiteLLM fails
            print(f"LLM call failed: {e}")
            return "I apologize, but I'm having trouble connecting to the AI service. Let me try to help you with the available tools directly."

    def _parse_action(self, response: str) -> Tuple[Optional[str], Optional[str], Optional[List[str]]]:
        """Parse action from LLM response"""
        # Look for Action: pattern
        action_match = re.search(r'Action:\s*(\w+)', response, re.IGNORECASE)

        # Look for Action Input: pattern
        input_match = re.search(r'Action Input:\s*(.+?)(?=\n|$)', response, re.IGNORECASE)

        if action_match:
            action = action_match.group(1).lower()
            action_input = input_match.group(1).strip() if input_match else ""

            # Parse action input for tools that need multiple parameters
            if action in ["file_write"]:
                # For file_write, try to parse filepath and content
                parts = action_input.split(',', 1)
                if len(parts) == 2:
                    return action, None, [parts[0].strip().strip('"\''), parts[1].strip().strip('"\'')]

            return action, action_input.strip().strip('"\''), None

        return None, None, None

    def _execute_tool(self, tool_name: str, tool_input: str, tool_args: Optional[List[str]] = None) -> ToolResult:
        """Execute a tool with given input"""
        if tool_name not in self.tools:
            return ToolResult(success=False, result=None, error=f"Unknown tool: {tool_name}")

        try:
            tool_func = self.tools[tool_name]

            # Define tools that don't take any arguments (besides self)
            no_arg_tools = {"current_time"}

            if tool_args:
                # For tools with multiple arguments
                result = tool_func(*tool_args)
            elif tool_input and tool_name not in no_arg_tools:
                # For tools with single argument (but skip no-arg tools)
                result = tool_func(tool_input)
            else:
                # For tools with no arguments
                result = tool_func()

            return result
        except Exception as e:
            return ToolResult(success=False, result=None, error=f"Tool execution error: {str(e)}")

    def _format_conversation_step(self, step_num: int, thought: str, action: str, observation: str) -> str:
        """Format a conversation step in human-readable form"""
        formatted = f"\n{'='*50}\n"
        formatted += f"STEP {step_num}\n"
        formatted += f"{'='*50}\n"
        formatted += f"🤔 THOUGHT: {thought}\n"
        formatted += f"🔧 ACTION: {action}\n"
        formatted += f"📋 OBSERVATION: {observation}\n"
        return formatted

    def solve(self, user_query: str) -> str:
        """Main ReAct solving loop"""
        print(f"\n🚀 Starting to solve: '{user_query}'")
        print(f"📝 Using model: {self.model}")

        # Initialize the conversation
        system_prompt = f"""You are a helpful AI assistant that can use tools to solve problems. You follow a Reasoning and Acting (ReAct) pattern:

1. Think about the problem step by step
2. Choose the most appropriate tool to use
3. Execute the action
4. Observe the results
5. Repeat until you have a complete answer

{self._get_available_tools_description()}

For each step, format your response as:
Thought: [Your reasoning about what to do next]
Action: [tool_name]
Action Input: [input for the tool]

When you have enough information to answer the user's question, format your final response as:
Thought: [Your final reasoning]
Final Answer: [Your complete answer to the user]

Remember: Always think step by step and use tools when they can help provide better information.
"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query}
        ]

        for iteration in range(self.max_iterations):
            try:
                # Get response from LLM
                response = self._call_llm(messages)

                # Check if this is a final answer
                if "Final Answer:" in response:
                    final_answer = response.split("Final Answer:")[-1].strip()
                    print(f"\n✅ FINAL ANSWER: {final_answer}")
                    return final_answer

                # Extract thought
                thought_match = re.search(r'Thought:\s*(.+?)(?=\n|Action:|$)', response, re.IGNORECASE | re.DOTALL)
                thought = thought_match.group(1).strip() if thought_match else "Thinking..."

                # Parse action
                action_name, action_input, action_args = self._parse_action(response)

                if not action_name:
                    # If no clear action, treat as final answer
                    print(f"\n✅ FINAL ANSWER: {response}")
                    return response

                # Execute the action
                action_display = f"{action_name}({action_input})" if action_input else f"{action_name}()"
                if action_args:
                    action_display = f"{action_name}({', '.join(action_args)})"

                result = self._execute_tool(action_name, action_input, action_args)

                if result.success:
                    observation = f"Success: {result.result}"
                else:
                    observation = f"Error: {result.error}"

                # Print formatted step
                step_output = self._format_conversation_step(iteration + 1, thought, action_display, observation)
                print(step_output)

                # Add to conversation history
                messages.append({"role": "assistant", "content": response})
                messages.append({"role": "user", "content": f"Observation: {observation}"})

            except Exception as e:
                error_msg = f"Error in iteration {iteration + 1}: {str(e)}"
                print(f"\n❌ {error_msg}")

                # Try to recover by asking LLM to handle the error
                messages.append({"role": "user", "content": f"There was an error: {error_msg}. Please try a different approach."})

        # If we've exhausted iterations
        final_response = "I've reached the maximum number of iterations. Let me provide the best answer I can based on what I've learned."
        try:
            messages.append({"role": "user", "content": "Please provide your final answer based on the information gathered so far."})
            final_response = self._call_llm(messages)
        except:
            pass

        print(f"\n⚠️  PARTIAL ANSWER (max iterations reached): {final_response}")
        return final_response

def main():
    """Main conversation loop"""
    print("🤖 Welcome to the ReAct AI Agent!")
    print("=" * 50)
    print("I can help you with various tasks using different tools.")
    print("Type 'quit', 'exit', or 'bye' to end the conversation.\n")

    # Initialize agent with a default model (you can change this)
    try:
        agent = ReActAgent(model="gpt-3.5-turbo")  # Change to your preferred model
        print("✅ Agent initialized successfully!")
    except Exception as e:
        print(f"⚠️  Warning: Could not initialize with GPT model ({e})")
        print("The agent will still work but may have limited capabilities.")
        agent = ReActAgent(model="gpt-3.5-turbo")

    conversation_count = 0

    while True:
        try:
            # Get user input
            print(f"\n{'─' * 50}")
            user_input = input("🗣️  What can I help you with? ").strip()

            if not user_input:
                continue

            # Check for exit conditions
            if user_input.lower() in ['quit', 'exit', 'bye', 'goodbye']:
                print("\n👋 Goodbye! Thanks for using the ReAct AI Agent!")
                break

            # Check for help
            if user_input.lower() in ['help', 'h']:
                print("\n📚 Available commands:")
                print("- Ask any question and I'll try to help using available tools")
                print("- 'help' or 'h': Show this help message")
                print("- 'tools': List available tools")
                print("- 'quit', 'exit', 'bye': End conversation")
                continue

            if user_input.lower() == 'tools':
                print(f"\n🛠️  {agent._get_available_tools_description()}")
                continue

            conversation_count += 1
            print(f"\n💬 CONVERSATION #{conversation_count}")

            # Process the user's request
            answer = agent.solve(user_input)

            print(f"\n{'═' * 60}")
            print(f"📝 SUMMARY: {answer}")
            print(f"{'═' * 60}")

        except KeyboardInterrupt:
            print("\n\n👋 Interrupted by user. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ An unexpected error occurred: {str(e)}")
            print("🔄 Let's try again with your next question.")
            traceback.print_exc()

if __name__ == "__main__":
    main()

