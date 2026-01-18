"""CodeAct Agent: Self-generating and self-testing tool creator.

This agent can:
1. Generate Python code as tools when existing tools are insufficient
2. Persist generated tools to the tools directory
3. Test and evaluate generated tools
4. Iterate based on feedback if tools fail
"""

from __future__ import annotations

import os
import re
import sys
import json
import importlib
import traceback
import subprocess
from pathlib import Path
from typing import Annotated, Literal, List, Dict, Any, Optional

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

# Load environment variables with UTF-8 encoding
load_dotenv(encoding="utf-8")

# Configure Qwen LLM
llm = ChatOpenAI(
    model=os.getenv("QWEN_MODEL", "qwen-max"),
    base_url=os.getenv("DASHSCOPE_BASE_URL"),
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    streaming=True,
    temperature=0.7,
)


class CodeActState(TypedDict):
    """State for CodeAct Agent.
    
    Fields:
    - messages: conversation history
    - user_query: original user question
    - available_tools: list of available tool names
    - need_new_tool: whether a new tool needs to be generated
    - tool_name: name of the tool being created/used
    - tool_code: generated tool code
    - tool_description: description of the tool's functionality
    - test_result: result of tool testing
    - test_passed: whether the tool test passed
    - retry_count: number of code generation retries
    - max_retries: maximum allowed retries
    - error_feedback: error message for code regeneration
    - final_result: final execution result
    """
    messages: Annotated[list[BaseMessage], add_messages]
    user_query: str
    available_tools: List[str]
    need_new_tool: bool
    tool_name: str
    tool_code: str
    tool_description: str
    test_result: str
    test_passed: bool
    retry_count: int
    max_retries: int
    error_feedback: str
    final_result: str


# ==================== Utility Functions ====================

def get_available_tools() -> List[Dict[str, str]]:
    """Scan the tools directory and return available tools."""
    tools_dir = Path(__file__).parent / "tools"
    available_tools = []
    
    if not tools_dir.exists():
        return available_tools
    
    for file in tools_dir.glob("*.py"):
        if file.name.startswith("_"):
            continue
        
        try:
            # Read file and extract tool information
            content = file.read_text(encoding="utf-8")
            
            # Extract @tool decorated functions
            tool_pattern = r'@tool\s+def\s+(\w+)\s*\([^)]*\)\s*->\s*\w+:\s*"""([^"]+)"""'
            matches = re.findall(tool_pattern, content, re.DOTALL)
            
            for tool_name, description in matches:
                available_tools.append({
                    "name": tool_name,
                    "file": file.name,
                    "description": description.strip()[:200]
                })
        except Exception as e:
            print(f"[WARNING] Failed to parse {file.name}: {e}")
    
    return available_tools


def load_tool_dynamically(tool_name: str, tool_file: str):
    """Dynamically load a tool from the tools directory."""
    try:
        tools_dir = Path(__file__).parent / "tools"
        module_name = tool_file.replace(".py", "")
        
        # Add tools directory to sys.path if not already there
        tools_path = str(tools_dir)
        if tools_path not in sys.path:
            sys.path.insert(0, tools_path)
        
        # Import the module
        module = importlib.import_module(module_name)
        
        # Reload to get latest version
        importlib.reload(module)
        
        # Get the tool function
        if hasattr(module, tool_name):
            return getattr(module, tool_name)
        else:
            return None
    except Exception as e:
        print(f"[ERROR] Failed to load tool {tool_name} from {tool_file}: {e}")
        return None


# ==================== Node Functions ====================

def analyze_query_node(state: CodeActState) -> CodeActState:
    """Analyze user query and determine if existing tools are sufficient."""
    user_query = state["messages"][-1].content if state["messages"] else ""
    
    # Get available tools
    available_tools = get_available_tools()
    tool_names = [t["name"] for t in available_tools]
    tool_descriptions = "\n".join([f"- {t['name']}: {t['description']}" for t in available_tools])
    
    analysis_prompt = f"""你是一个智能工具分析助手。请分析用户的问题，判断现有工具是否足够完成任务。

现有可用工具：
{tool_descriptions if tool_descriptions else "（暂无可用工具）"}

用户问题：{user_query}

请分析：
1. 现有工具能否完成任务？
2. 如果不能，需要创建什么样的新工具？

请以JSON格式返回：
{{
    "need_new_tool": true/false,
    "reason": "分析理由",
    "existing_tool": "如果可用现有工具，填写工具名称",
    "new_tool_description": "如果需要新工具，描述其功能"
}}

只输出JSON，不要其他内容："""
    
    response = llm.invoke(analysis_prompt)
    
    try:
        content = response.content.strip()
        # Extract JSON
        start_idx = content.find('{')
        end_idx = content.rfind('}') + 1
        if start_idx != -1 and end_idx > start_idx:
            json_str = content[start_idx:end_idx]
            analysis = json.loads(json_str)
        else:
            # Default: need new tool
            analysis = {
                "need_new_tool": True,
                "reason": "无法解析分析结果",
                "new_tool_description": user_query
            }
    except Exception as e:
        print(f"[WARNING] Failed to parse analysis: {e}")
        analysis = {
            "need_new_tool": True,
            "reason": "解析失败，默认创建新工具",
            "new_tool_description": user_query
        }
    
    print(f"\n[INFO] Query Analysis:")
    print(f"  - Need new tool: {analysis.get('need_new_tool', True)}")
    print(f"  - Reason: {analysis.get('reason', '')}")
    
    return {
        "messages": state.get("messages", []),
        "user_query": user_query,
        "available_tools": tool_names,
        "need_new_tool": analysis.get("need_new_tool", True),
        "tool_description": analysis.get("new_tool_description", user_query),
        "retry_count": 0,
        "max_retries": state.get("max_retries", 3),
        "tool_name": state.get("tool_name", ""),
        "tool_code": state.get("tool_code", ""),
        "test_result": state.get("test_result", ""),
        "test_passed": state.get("test_passed", False),
        "error_feedback": state.get("error_feedback", ""),
        "final_result": state.get("final_result", ""),
    }


def generate_tool_code_node(state: CodeActState) -> CodeActState:
    """Generate Python code for the required tool."""
    user_query = state.get("user_query", "")
    tool_description = state.get("tool_description", "")
    error_feedback = state.get("error_feedback", "")
    retry_count = state.get("retry_count", 0)
    
    # Construct prompt based on whether this is a retry
    if error_feedback:
        code_gen_prompt = f"""你是一个专业的Python代码生成器。之前生成的代码执行失败，请根据错误反馈重新生成代码。

用户需求：{user_query}
工具功能描述：{tool_description}

之前的错误反馈：
{error_feedback}

请生成一个Python函数，要求：
1. 使用 @tool 装饰器（从 langchain_core.tools 导入）
2. 函数名使用 snake_case 风格，以 _tool 结尾
3. 包含完整的类型注解和文档字符串
4. 必须包含所有必要的 import 语句
5. 代码必须健壮，包含错误处理
6. **修复之前的错误，确保代码能正确执行**
7. **如果使用第三方库（如pandas、numpy、openpyxl等），系统会自动安装，无需担心依赖问题**

请按以下格式输出：

TOOL_NAME: 工具名称（snake_case）
TOOL_CODE:
```python
完整的工具代码（包含所有导入和函数定义）
```

只输出上述格式，不要其他内容："""
    else:
        code_gen_prompt = f"""你是一个专业的Python代码生成器。请根据用户需求生成一个可执行的工具函数。

用户需求：{user_query}
工具功能描述：{tool_description}

请生成一个Python函数，要求：
1. 使用 @tool 装饰器（从 langchain_core.tools 导入）
2. 函数名使用 snake_case 风格，以 _tool 结尾
3. 包含完整的类型注解和文档字符串
4. 必须包含所有必要的 import 语句
5. 代码必须健壮，包含错误处理
6. 返回类型为 str，便于展示结果
7. **可以自由使用第三方库（如pandas、numpy、openpyxl、requests、beautifulsoup4等），系统会自动安装缺失的依赖**

请按以下格式输出：

TOOL_NAME: 工具名称（snake_case）
TOOL_CODE:
```python
完整的工具代码（包含所有导入和函数定义）
```

只输出上述格式，不要其他内容："""
    
    response = llm.invoke(code_gen_prompt)
    content = response.content
    
    # Extract tool name
    tool_name_match = re.search(r'TOOL_NAME:\s*(\w+)', content)
    if tool_name_match:
        tool_name = tool_name_match.group(1)
    else:
        tool_name = f"generated_tool_{retry_count}"
    
    # Extract code
    code_match = re.search(r'TOOL_CODE:\s*```python\s*\n(.*?)\n```', content, re.DOTALL)
    if code_match:
        tool_code = code_match.group(1)
    else:
        # Try without language specifier
        code_match = re.search(r'```\s*\n(.*?)\n```', content, re.DOTALL)
        if code_match:
            tool_code = code_match.group(1)
        else:
            tool_code = "# Failed to extract code\npass"
    
    print(f"\n[INFO] Generated Tool Code (Attempt {retry_count + 1}):")
    print(f"  - Tool Name: {tool_name}")
    print(f"  - Code Length: {len(tool_code)} characters")
    
    return {
        **state,
        "tool_name": tool_name,
        "tool_code": tool_code,
    }


def check_and_install_dependencies(tool_code: str) -> tuple[bool, str]:
    """Check and install missing dependencies from tool code.
    
    Args:
        tool_code: The generated tool code
        
    Returns:
        tuple: (success: bool, message: str)
    """
    print("\n[INFO] Checking dependencies...")
    
    # Extract import statements (handle indentation)
    import_pattern = r'^\s*(?:from|import)\s+([a-zA-Z0-9_]+)'
    imports = re.findall(import_pattern, tool_code, re.MULTILINE)
    
    # Standard library and already available modules
    stdlib_modules = {
        'os', 'sys', 're', 'json', 'datetime', 'time', 'math', 'random',
        'pathlib', 'typing', 'collections', 'itertools', 'functools',
        'traceback', 'subprocess', 'io', 'csv', 'copy', 'pickle',
        'langchain_core', 'langchain_openai', 'langchain_community',
        'langgraph', 'dotenv'
    }
    
    # Check which modules need to be installed
    missing_modules = []
    for module in set(imports):
        if module in stdlib_modules:
            continue
        
        try:
            importlib.import_module(module)
            print(f"[INFO] ✓ {module} already installed")
        except ImportError:
            missing_modules.append(module)
            print(f"[INFO] ✗ {module} not found, needs installation")
    
    # Install missing modules
    if missing_modules:
        print(f"\n[INFO] Installing {len(missing_modules)} missing dependencies...")
        for module in missing_modules:
            try:
                print(f"[INFO] Installing {module}...")
                result = subprocess.run(
                    [sys.executable, "-m", "pip", "install", module],
                    capture_output=True,
                    text=True,
                    timeout=60
                )
                
                if result.returncode == 0:
                    print(f"[INFO] ✓ {module} installed successfully")
                else:
                    error_msg = f"Failed to install {module}: {result.stderr}"
                    print(f"[ERROR] {error_msg}")
                    return False, error_msg
            except subprocess.TimeoutExpired:
                error_msg = f"Timeout while installing {module}"
                print(f"[ERROR] {error_msg}")
                return False, error_msg
            except Exception as e:
                error_msg = f"Error installing {module}: {str(e)}"
                print(f"[ERROR] {error_msg}")
                return False, error_msg
        
        print(f"[INFO] All dependencies installed successfully")
    else:
        print(f"[INFO] No additional dependencies needed")
    
    return True, "Dependencies check passed"


def persist_tool_node(state: CodeActState) -> CodeActState:
    """Persist the generated tool code to the tools directory."""
    tool_name = state.get("tool_name", "")
    tool_code = state.get("tool_code", "")
    
    try:
        # Check and install dependencies first
        success, message = check_and_install_dependencies(tool_code)
        if not success:
            return {
                **state,
                "error_feedback": f"Dependency installation failed: {message}",
                "test_passed": False,
            }
        
        tools_dir = Path(__file__).parent / "tools"
        tools_dir.mkdir(exist_ok=True)
        
        # Create tool file
        tool_file = tools_dir / f"{tool_name}.py"
        tool_file.write_text(tool_code, encoding="utf-8")
        
        print(f"\n[INFO] Tool persisted to: {tool_file}")
        
        return {
            **state,
        }
    except Exception as e:
        error_msg = f"Failed to persist tool: {str(e)}"
        print(f"[ERROR] {error_msg}")
        return {
            **state,
            "error_feedback": error_msg,
            "test_passed": False,
        }


def test_tool_node(state: CodeActState) -> CodeActState:
    """Test the generated tool to ensure it works correctly."""
    tool_name = state.get("tool_name", "")
    user_query = state.get("user_query", "")
    
    print(f"\n[INFO] Testing tool: {tool_name}")
    
    try:
        # Load the tool dynamically
        tool_func = load_tool_dynamically(tool_name, f"{tool_name}.py")
        
        if tool_func is None:
            raise Exception(f"Failed to load tool function {tool_name}")
        
        # Determine parameter name
        import inspect
        sig = inspect.signature(tool_func.func if hasattr(tool_func, 'func') else tool_func)
        param_name = list(sig.parameters.keys())[0] if sig.parameters else "input"
        
        # Generate test input based on user query
        test_prompt = f"""根据用户需求和工具名称，生成一个合适的测试输入。

用户需求：{user_query}
工具名称：{tool_name}
工具参数名：{param_name}

请以JSON格式返回测试输入：
{{
    "test_input": "测试输入值或参数"
}}

只输出JSON，不要其他内容："""
        
        response = llm.invoke(test_prompt)
        content = response.content.strip()
        
        # Extract JSON
        start_idx = content.find('{')
        end_idx = content.rfind('}') + 1
        if start_idx != -1 and end_idx > start_idx:
            json_str = content[start_idx:end_idx]
            test_data = json.loads(json_str)
            test_input = test_data.get("test_input", "test")
        else:
            test_input = "test"
        
        print(f"[INFO] Test input ({param_name}): {test_input}")
        
        # Execute the tool
        if hasattr(tool_func, 'invoke'):
            result = tool_func.invoke({param_name: test_input})
        else:
            result = tool_func(**{param_name: test_input})
        
        print(f"[INFO] Test result: {str(result)[:200]}...")
        
        # Evaluate test result
        eval_prompt = f"""请评估以下工具测试结果是否符合预期。

用户需求：{user_query}
工具名称：{tool_name}
测试输入：{test_input}
测试输出：{str(result)[:500]}

请判断：
1. 工具是否正确执行（没有异常）？
2. 输出结果是否合理？

请以JSON格式返回：
{{
    "passed": true/false,
    "reason": "评估理由",
    "feedback": "如果失败，提供改进建议"
}}

只输出JSON，不要其他内容："""
        
        eval_response = llm.invoke(eval_prompt)
        eval_content = eval_response.content.strip()
        
        # Extract JSON
        start_idx = eval_content.find('{')
        end_idx = eval_content.rfind('}') + 1
        if start_idx != -1 and end_idx > start_idx:
            json_str = eval_content[start_idx:end_idx]
            evaluation = json.loads(json_str)
        else:
            # Default: consider it passed if no exception
            evaluation = {"passed": True, "reason": "执行成功"}
        
        test_passed = evaluation.get("passed", True)
        feedback = evaluation.get("feedback", "")
        
        print(f"[INFO] Test evaluation: {'PASSED' if test_passed else 'FAILED'}")
        print(f"[INFO] Reason: {evaluation.get('reason', '')}")
        
        return {
            **state,
            "test_result": str(result),
            "test_passed": test_passed,
            "error_feedback": feedback if not test_passed else "",
        }
        
    except Exception as e:
        error_trace = traceback.format_exc()
        error_msg = f"Tool execution failed:\n{error_trace}"
        print(f"[ERROR] {error_msg}")
        
        return {
            **state,
            "test_result": "",
            "test_passed": False,
            "error_feedback": error_msg,
        }


def use_existing_tool_node(state: CodeActState) -> CodeActState:
    """Use an existing tool to answer the user query."""
    user_query = state.get("user_query", "")
    available_tools = get_available_tools()
    
    # Select the most appropriate tool
    selection_prompt = f"""请从以下可用工具中选择最合适的工具来回答用户问题。

用户问题：{user_query}

可用工具：
{json.dumps([{"name": t["name"], "description": t["description"]} for t in available_tools], ensure_ascii=False, indent=2)}

请以JSON格式返回：
{{
    "selected_tool": "工具名称",
    "input": "传递给工具的输入"
}}

只输出JSON，不要其他内容："""
    
    response = llm.invoke(selection_prompt)
    content = response.content.strip()
    
    try:
        # Extract JSON
        start_idx = content.find('{')
        end_idx = content.rfind('}') + 1
        if start_idx != -1 and end_idx > start_idx:
            json_str = content[start_idx:end_idx]
            selection = json.loads(json_str)
        else:
            selection = {"selected_tool": available_tools[0]["name"], "input": user_query}
        
        tool_name = selection.get("selected_tool", "")
        tool_input = selection.get("input", user_query)
        
        # Find the tool file
        tool_file = None
        for t in available_tools:
            if t["name"] == tool_name:
                tool_file = t["file"]
                break
        
        if tool_file:
            # Load and execute the tool
            tool_func = load_tool_dynamically(tool_name, tool_file)
            
            if tool_func:
                if hasattr(tool_func, 'invoke'):
                    result = tool_func.invoke({"input": tool_input})
                else:
                    result = tool_func(tool_input)
                
                final_result = f"使用工具 {tool_name} 的结果：\n{result}"
            else:
                final_result = f"无法加载工具 {tool_name}"
        else:
            final_result = f"未找到工具 {tool_name}"
        
        print(f"\n[INFO] Using existing tool: {tool_name}")
        print(f"[INFO] Result: {final_result[:200]}...")
        
        return {
            **state,
            "final_result": final_result,
        }
        
    except Exception as e:
        error_msg = f"使用现有工具失败: {str(e)}"
        print(f"[ERROR] {error_msg}")
        return {
            **state,
            "final_result": error_msg,
        }


def execute_tool_node(state: CodeActState) -> CodeActState:
    """Execute the generated and tested tool with user query."""
    tool_name = state.get("tool_name", "")
    user_query = state.get("user_query", "")
    
    print(f"\n[INFO] Executing tool: {tool_name}")
    
    try:
        # Load the tool
        tool_func = load_tool_dynamically(tool_name, f"{tool_name}.py")
        
        if tool_func is None:
            raise Exception(f"Failed to load tool {tool_name}")
        
        # Determine parameter name
        import inspect
        sig = inspect.signature(tool_func.func if hasattr(tool_func, 'func') else tool_func)
        param_name = list(sig.parameters.keys())[0] if sig.parameters else "input"
        
        # Execute with user query
        if hasattr(tool_func, 'invoke'):
            result = tool_func.invoke({param_name: user_query})
        else:
            result = tool_func(**{param_name: user_query})
        
        final_result = f"工具 {tool_name} 执行结果：\n{result}"
        
        print(f"[INFO] Execution successful")
        print(f"[INFO] Result: {str(result)[:200]}...")
        
        # Add result to messages
        new_messages = [AIMessage(content=final_result)]
        
        return {
            **state,
            "final_result": final_result,
            "messages": state["messages"] + new_messages,
        }
        
    except Exception as e:
        error_msg = f"工具执行失败: {str(e)}\n{traceback.format_exc()}"
        print(f"[ERROR] {error_msg}")
        
        new_messages = [AIMessage(content=error_msg)]
        
        return {
            **state,
            "final_result": error_msg,
            "messages": state["messages"] + new_messages,
        }


def increment_retry_node(state: CodeActState) -> CodeActState:
    """Increment retry counter and prepare for regeneration."""
    retry_count = state.get("retry_count", 0) + 1
    error_feedback = state.get("error_feedback", "")
    
    print(f"\n[INFO] Retrying code generation (Attempt {retry_count + 1})...")
    print(f"[INFO] Feedback: {error_feedback[:200]}...")
    
    return {
        **state,
        "retry_count": retry_count,
    }


# ==================== Conditional Edges ====================

def should_generate_tool(state: CodeActState) -> Literal["generate_tool", "use_existing_tool"]:
    """Decide whether to generate a new tool or use existing one."""
    need_new_tool = state.get("need_new_tool", True)
    
    if need_new_tool:
        print("\n[DECISION] Generating new tool...")
        return "generate_tool"
    else:
        print("\n[DECISION] Using existing tool...")
        return "use_existing_tool"


def should_retry_generation(state: CodeActState) -> Literal["retry", "execute_tool", "failed"]:
    """Decide whether to retry code generation based on test result."""
    test_passed = state.get("test_passed", False)
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 3)
    
    if test_passed:
        print("\n[DECISION] Test passed, executing tool...")
        return "execute_tool"
    elif retry_count < max_retries:
        print(f"\n[DECISION] Test failed, retrying ({retry_count + 1}/{max_retries})...")
        return "retry"
    else:
        print(f"\n[DECISION] Max retries reached, marking as failed...")
        return "failed"


def handle_failure_node(state: CodeActState) -> CodeActState:
    """Handle case when tool generation fails after max retries."""
    error_feedback = state.get("error_feedback", "")
    
    failure_message = f"""工具生成失败，已达到最大重试次数。

最后的错误信息：
{error_feedback}

建议：
1. 检查需求是否过于复杂
2. 尝试简化问题描述
3. 手动创建工具并放入 tools 目录"""
    
    print(f"\n[ERROR] {failure_message}")
    
    new_messages = [AIMessage(content=failure_message)]
    
    return {
        **state,
        "final_result": failure_message,
        "messages": state["messages"] + new_messages,
    }


# ==================== Build Graph ====================

def create_codeact_graph() -> StateGraph:
    """Create the CodeAct agent graph."""
    workflow = StateGraph(CodeActState)
    
    # Add nodes
    workflow.add_node("analyze_query", analyze_query_node)
    workflow.add_node("generate_tool_code", generate_tool_code_node)
    workflow.add_node("persist_tool", persist_tool_node)
    workflow.add_node("test_tool", test_tool_node)
    workflow.add_node("use_existing_tool", use_existing_tool_node)
    workflow.add_node("execute_tool", execute_tool_node)
    workflow.add_node("increment_retry", increment_retry_node)
    workflow.add_node("handle_failure", handle_failure_node)
    
    # Define edges
    workflow.set_entry_point("analyze_query")
    
    # Branch: generate new tool or use existing
    workflow.add_conditional_edges(
        "analyze_query",
        should_generate_tool,
        {
            "generate_tool": "generate_tool_code",
            "use_existing_tool": "use_existing_tool",
        }
    )
    
    # Tool generation pipeline
    workflow.add_edge("generate_tool_code", "persist_tool")
    workflow.add_edge("persist_tool", "test_tool")
    
    # Test result branch
    workflow.add_conditional_edges(
        "test_tool",
        should_retry_generation,
        {
            "execute_tool": "execute_tool",
            "retry": "increment_retry",
            "failed": "handle_failure",
        }
    )
    
    # Retry loop: increment counter -> regenerate code
    workflow.add_edge("increment_retry", "generate_tool_code")
    
    # End states
    workflow.add_edge("use_existing_tool", END)
    workflow.add_edge("execute_tool", END)
    workflow.add_edge("handle_failure", END)
    
    return workflow.compile()


# Create the graph
graph = create_codeact_graph()


# ==================== Main Entry Point ====================

if __name__ == "__main__":
    """Test the CodeAct agent."""
    print("=" * 80)
    print("CodeAct Agent - Self-generating Tool Creator")
    print("=" * 80)
    
    # Test query
    test_query = "帮我生成一个斐波那契数列的前n项"
    
    print(f"\n用户问题: {test_query}\n")
    
    initial_state = {
        "messages": [HumanMessage(content=test_query)],
        "user_query": "",
        "available_tools": [],
        "need_new_tool": False,
        "tool_name": "",
        "tool_code": "",
        "tool_description": "",
        "test_result": "",
        "test_passed": False,
        "retry_count": 0,
        "max_retries": 3,
        "error_feedback": "",
        "final_result": "",
    }
    
    result = graph.invoke(initial_state)
    
    print("\n" + "=" * 80)
    print("最终结果:")
    print("=" * 80)
    print(result.get("final_result", "No result"))
