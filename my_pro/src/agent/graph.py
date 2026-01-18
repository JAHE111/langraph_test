"""Agentic RAG system with query rewriting, per-subquestion retrieval and reranking.

Implements a sophisticated RAG pipeline:
1. Query rewriting with sub-question decomposition
2. For EACH sub-question independently:
   - Internal database search (cached)
   - Web search (Aliyun IQS, real-time)
   - Rerank combined results
   - Return top 5 results
3. Combine all top-5 results from all sub-questions
4. Relevance evaluation with loop-back for poor results
5. Generate final answer
"""

from __future__ import annotations

import os
import json
import requests
from functools import lru_cache
from typing import Annotated, Literal, List, Dict, Any

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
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
    temperature=0.1,
)


class AgenticRAGState(TypedDict):
    """State for Agentic RAG system.
    
    Fields:
    - messages: conversation history
    - original_question: user's original question
    - sub_questions: decomposed sub-questions
    - all_results: combined results (each sub-question contributes top 5)
    - relevance_score: relevance evaluation score (0-10)
    - retry_count: number of retrieval retries
    - final_answer: generated answer
    """
    messages: Annotated[list[BaseMessage], add_messages]
    original_question: str
    sub_questions: List[str]
    all_results: List[Dict[str, Any]]
    relevance_score: float
    retry_count: int
    final_answer: str


# ==================== Node Functions ====================

def query_rewriting_node(state: AgenticRAGState) -> AgenticRAGState:
    """Rewrite query into sub-questions for better retrieval."""
    original_question = state["messages"][-1].content if state["messages"] else ""
    
    rewrite_prompt = f"""你是一个专业的信息检索助手。请将以下复杂问题拆解为2-4个**抽象、独立、可检索**的子问题。

要求：
1. 聚焦事实性信息（如人物履历、作品职员表、事件时间线等）；
2. 针对影视相关资料，必须严格按照以下优先级顺序检索：**百度百科 > 豆瓣 > 微博**。子问题中应包含对应的来源关键词以引导搜索；
3. 每个子问题应能通过知识库单独回答；
4. 以JSON列表格式返回，例如：["子问题1", "子问题2", "子问题3"]
5. 不要添加编号或其他格式，只输出JSON数组

示例：
输入：张艺谋有没有执导过电影《流浪地球》？
输出：["百度百科 电影《流浪地球》 导演", "豆瓣 张艺谋 导演作品", "微博 张艺谋 动态"]

原始问题：{original_question}

请输出JSON格式的子问题列表："""
    
    response = llm.invoke(rewrite_prompt)
    
    try:
        # Extract JSON from response
        content = response.content.strip()
        # Try to find JSON array in the response
        start_idx = content.find('[')
        end_idx = content.rfind(']') + 1
        if start_idx != -1 and end_idx > start_idx:
            json_str = content[start_idx:end_idx]
            sub_questions = json.loads(json_str)
        else:
            # Fallback: use original question
            sub_questions = [original_question]
    except Exception as e:
        print(f"[WARNING] Failed to parse sub-questions: {e}")
        sub_questions = [original_question]
    
    print(f"[INFO] Query rewriting completed: {len(sub_questions)} sub-questions generated")
    for idx, sq in enumerate(sub_questions, 1):
        print(f"  {idx}. {sq}")
    
    return {
        **state,
        "original_question": original_question,
        "sub_questions": sub_questions,
        "retry_count": state.get("retry_count", 0),
    }


@lru_cache(maxsize=500)
def cached_internal_search(query: str) -> str:
    """Cached internal database search (simulated).
    
    In production, replace this with actual database query.
    Cache size is 500 to store frequent queries and sub-questions.
    
    Args:
        query: Search query (could be original question or sub-question)
        
    Returns:
        JSON string with search results
    """
    # TODO: Replace with actual internal database query
    # This is a placeholder that simulates internal search
    print(f"[INFO] [CACHE MISS] Searching internal database for: {query}")
    
    # Simulated internal search results
    # In production, this would query your actual database
    # Example: Query project "小敏家" cast and crew information
    return json.dumps({
        "query": query,
        "results": [
            {
                "title": f"内部文档关于 '{query}' 的信息",
                "content": f"这是关于 {query} 的内部数据库信息(模拟)",
                "source": "internal_db",
                "score": 0.8
            }
        ],
        "found": False  # Set to False to trigger web search in demo
    })


def aliyun_iqs_search(query: str, api_key: str) -> List[Dict[str, Any]]:
    """Real-time web search using Aliyun IQS HTTP API (NO CACHE).
    
    Use Aliyun IQS unified search API for real-time web search.
    Results are NOT cached because they need to be real-time.
    
    Args:
        query: Search query
        api_key: Aliyun IQS API key
        
    Returns:
        List of search result dictionaries
    """
    print(f"[INFO] Real-time web search (no cache) via Aliyun IQS for: {query}")
    
    try:
        url = "https://cloud-iqs.aliyuncs.com/search/unified"
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "query": query,
            "engineType": "Generic",
            "contents": {
                "mainText": True,
                "markdownText": False,
                "summary": False,
                "rerankScore": True
            }
        }
        
        response = requests.post(url, headers=headers, json=payload, timeout=15)
        
        if response.status_code == 200:
            data = response.json()
            
            # Parse IQS response
            results = []
            items = data.get("pageItems", [])
            
            for item in items:
                results.append({
                    "title": item.get("title", ""),
                    "content": item.get("mainText", "") or item.get("snippet", ""),
                    "url": item.get("link", ""),
                    "source": "aliyun_iqs",
                    "score": item.get("rerankScore", 0.7)
                })
            
            print(f"[INFO] IQS returned {len(results)} results")
            return results
        else:
            print(f"[WARNING] IQS API returned status {response.status_code}: {response.text}")
            return []
            
    except Exception as e:
        print(f"[ERROR] Aliyun IQS search failed for '{query}': {e}")
        # Return fallback result
        return [{
            "title": f"搜索结果: {query}",
            "content": f"关于 '{query}' 的网络搜索信息(API调用失败: {str(e)})",
            "source": "iqs_fallback",
            "score": 0.5
        }]


def process_single_subquestion(sub_question: str, iqs_api_key: str) -> List[Dict[str, Any]]:
    """Process a single sub-question: internal search + web search + reranking.
    
    Args:
        sub_question: The sub-question to process
        iqs_api_key: Aliyun IQS API key
        
    Returns:
        Top 5 reranked results for this sub-question
    """
    print(f"\n[INFO] Processing sub-question: {sub_question}")
    
    # Step 1: Internal search (cached)
    internal_results = []
    try:
        result_json = cached_internal_search(sub_question)
        result_data = json.loads(result_json)
        if result_data.get("found", False):
            internal_results = result_data.get("results", [])
            print(f"[INFO] Internal search found {len(internal_results)} results")
    except Exception as e:
        print(f"[ERROR] Internal search failed: {e}")
    
    # Step 2: Web search (real-time, no cache)
    web_results = []
    try:
        web_results = aliyun_iqs_search(sub_question, iqs_api_key)
        print(f"[INFO] Web search found {len(web_results)} results")
    except Exception as e:
        print(f"[ERROR] Web search failed: {e}")
    
    # Step 3: Combine results
    all_results = internal_results + web_results
    
    if not all_results:
        print(f"[WARNING] No results found for sub-question: {sub_question}")
        return []
    
    # Step 4: Rerank results for this sub-question
    reranked_results = rerank_subquestion_results(sub_question, all_results)
    
    # Step 5: Return top 5 results
    top_results = reranked_results[:5]
    print(f"[INFO] Returning top {len(top_results)} results for sub-question")
    
    return top_results


def rerank_subquestion_results(sub_question: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rerank results for a single sub-question.
    
    Args:
        sub_question: The sub-question
        results: List of search results to rerank
        
    Returns:
        Reranked list of results
    """
    if len(results) <= 1:
        return results
    
    print(f"[INFO] Reranking {len(results)} results for sub-question")
    
    # Prepare results text
    results_text = "\n\n".join([
        f"结果{i+1}:\n标题: {r.get('title', '')}\n内容: {r.get('content', '')[:200]}...\n来源: {r.get('source', '')}"
        for i, r in enumerate(results)
    ])
    
    rerank_prompt = f"""请根据以下检索结果与子问题的相关性进行重新排序。

子问题：{sub_question}

检索结果：
{results_text}

请输出重新排序后的结果编号列表（从最相关到最不相关），格式为JSON数组，例如：[1, 3, 2, 4]
只输出数字数组，不要其他内容："""
    
    try:
        response = llm.invoke(rerank_prompt)
        content = response.content.strip()
        
        # Extract JSON array
        start_idx = content.find('[')
        end_idx = content.rfind(']') + 1
        if start_idx != -1 and end_idx > start_idx:
            json_str = content[start_idx:end_idx]
            ranking = json.loads(json_str)
            
            # Reorder results based on ranking
            reranked_results = []
            for idx in ranking:
                if 0 < idx <= len(results):
                    reranked_results.append(results[idx - 1])
            
            # Add any missing results
            for i, result in enumerate(results):
                if (i + 1) not in ranking:
                    reranked_results.append(result)
            
            print(f"[INFO] Reranking successful")
            return reranked_results
    except Exception as e:
        print(f"[WARNING] Reranking failed: {e}, using original order")
    
    return results


def retrieval_and_reranking_node(state: AgenticRAGState) -> AgenticRAGState:
    """Process all sub-questions: each goes through internal + web search + reranking.
    
    Each sub-question independently:
    1. Searches internal database (cached)
    2. Searches web (real-time via Aliyun IQS)
    3. Reranks combined results
    4. Returns top 5 results
    
    Final output: all top-5 results from all sub-questions combined
    """
    sub_questions = state.get("sub_questions", [])
    iqs_api_key = os.getenv("ALIYUN_IQS_API_KEY")
    
    all_results = []
    
    print(f"\n{'='*80}")
    print(f"Processing {len(sub_questions)} sub-questions independently")
    print(f"{'='*80}")
    
    for idx, sub_question in enumerate(sub_questions):
        print(f"\n--- Sub-question {idx+1}/{len(sub_questions)} ---")
        
        # Process this sub-question: internal + web + rerank -> top 5
        top_results = process_single_subquestion(sub_question, iqs_api_key)
        
        # Add sub-question context to each result
        for result in top_results:
            result["sub_question"] = sub_question
        
        all_results.extend(top_results)
    
    print(f"\n{'='*80}")
    print(f"Total results collected: {len(all_results)} (max {len(sub_questions) * 5})")
    print(f"{'='*80}\n")
    
    return {
        **state,
        "all_results": all_results,
    }


def relevance_evaluation_node(state: AgenticRAGState) -> AgenticRAGState:
    """Evaluate relevance of retrieved results to original question."""
    original_question = state.get("original_question", "")
    all_results = state.get("all_results", [])
    
    if not all_results:
        return {**state, "relevance_score": 0.0}
    
    # Prepare results summary for evaluation
    results_summary = "\n".join([
        f"- {r.get('title', '')}: {r.get('content', '')[:100]}..."
        for r in all_results[:5]  # Top 5 results
    ])
    
    eval_prompt = f"""请评估以下检索结果与原始问题的相关性。

原始问题：{original_question}

检索结果摘要：
{results_summary}

请给出0-10的相关性评分：
- 0-3分：检索结果基本无法回答原问题
- 4-6分：检索结果部分相关，但信息不足
- 7-10分：检索结果高度相关，可以很好地回答原问题

只输出一个数字分数（0-10），不要其他内容："""
    
    try:
        response = llm.invoke(eval_prompt)
        score_text = response.content.strip()
        
        # Extract number from response
        import re
        numbers = re.findall(r'\d+', score_text)
        if numbers:
            score = float(numbers[0])
            score = max(0, min(10, score))  # Clamp to 0-10
        else:
            score = 5.0  # Default middle score
    except Exception as e:
        print(f"[WARNING] Relevance evaluation failed: {e}")
        score = 5.0
    
    return {
        **state,
        "relevance_score": score,
    }


def answer_generation_node(state: AgenticRAGState) -> AgenticRAGState:
    """Generate final answer based on retrieved and reranked results."""
    original_question = state.get("original_question", "")
    all_results = state.get("all_results", [])
    
    if not all_results:
        final_answer = "抱歉，未能检索到相关信息来回答您的问题。"
    else:
        # Prepare context from top results with clear indices
        context_items = []
        for i, r in enumerate(all_results[:5]):
            source_str = f"来源：{r.get('source', '未知')}"
            if r.get('url'):
                source_str += f", 链接：{r.get('url')}"
            
            item = f"资料[{i+1}]:\n标题: {r.get('title', '无标题')}\n内容: {r.get('content', '')}\n({source_str})"
            context_items.append(item)
            
        context = "\n\n".join(context_items)
        
        answer_prompt = f"""你是一个专业的助手。请基于以下检索到的参考资料，准确地回答用户的问题。

用户问题：{original_question}

参考资料：
{context}

要求：
1. 答案必须准确、完整地回答用户问题。
2. **必须在回复的正文中给出判断依据**：使用 [n] 格式标注你引用的是哪一份参考资料（n 为参考资料的编号）。
3. 优先使用参考资料中的信息。如果资料不足以回答，请明确说明。
4. 保持答案简洁、专业、有条理。
5. **在回答的末尾，必须列出对应的参考信息列表**，格式如下：
   参考信息：
   [1] 标题 - 来源/链接
   [2] 标题 - 来源/链接
   ...

请回答："""
        
        response = llm.invoke(answer_prompt)
        final_answer = response.content
    
    # Add answer to messages
    new_messages = [AIMessage(content=final_answer)]
    
    return {
        **state,
        "final_answer": final_answer,
        "messages": state["messages"] + new_messages,
    }


# ==================== Conditional Edges ====================

def should_retry_retrieval(state: AgenticRAGState) -> Literal["retry", "generate_answer"]:
    """Decide whether to retry retrieval based on relevance score."""
    relevance_score = state.get("relevance_score", 0)
    retry_count = state.get("retry_count", 0)
    
    # If relevance is low (< 6) and haven't retried too many times, retry
    if relevance_score < 6.0 and retry_count < 2:
        print(f"[INFO] Low relevance score ({relevance_score}), retrying retrieval (attempt {retry_count + 1})")
        return "retry"
    else:
        return "generate_answer"


def retry_with_refinement(state: AgenticRAGState) -> AgenticRAGState:
    """Refine query and retry retrieval."""
    # Increment retry count
    retry_count = state.get("retry_count", 0) + 1
    
    # Refine the sub-questions based on previous results
    original_question = state.get("original_question", "")
    previous_results = state.get("all_results", [])
    
    refine_prompt = f"""之前的检索结果相关性不足。作为专业的信息检索助手，请重新拆解问题，生成新的子问题来改进检索效果。

要求：
1. 聚焦事实性信息（如人物履历、作品职员表、事件时间线等）；
2. 针对影视相关资料，必须严格按照以下优先级顺序检索：**百度百科 > 豆瓣 > 微博**。子问题应包含对应的来源关键词以引导搜索；
3. 子问题应更具体、更精准，避免与之前的失败检索重复；
4. 生成2-4个新的子问题；
5. 以JSON列表格式返回，例如：["子问题1", "子问题2"]
6. 不要添加编号或其他格式，只输出JSON数组

原始问题：{original_question}

之前检索到的内容：
{json.dumps([r.get('title', '') for r in previous_results[:3]], ensure_ascii=False)}

请输出JSON格式的新子问题列表："""
    
    response = llm.invoke(refine_prompt)
    
    try:
        content = response.content.strip()
        start_idx = content.find('[')
        end_idx = content.rfind(']') + 1
        if start_idx != -1 and end_idx > start_idx:
            json_str = content[start_idx:end_idx]
            sub_questions = json.loads(json_str)
        else:
            sub_questions = state.get("sub_questions", [])
    except Exception as e:
        print(f"[WARNING] Failed to refine sub-questions: {e}")
        sub_questions = state.get("sub_questions", [])
    
    print(f"[INFO] Query refinement (retry {retry_count}): {len(sub_questions)} new sub-questions generated")
    for idx, sq in enumerate(sub_questions, 1):
        print(f"  {idx}. {sq}")
    
    return {
        **state,
        "sub_questions": sub_questions,
        "retry_count": retry_count,
    }


# ==================== Build Graph ====================

def create_agentic_rag_graph() -> StateGraph:
    """Create the Agentic RAG graph."""
    workflow = StateGraph(AgenticRAGState)
    
    # Add nodes
    workflow.add_node("query_rewriting", query_rewriting_node)
    workflow.add_node("retrieval_and_reranking", retrieval_and_reranking_node)
    workflow.add_node("relevance_evaluation", relevance_evaluation_node)
    workflow.add_node("retry_refinement", retry_with_refinement)
    workflow.add_node("answer_generation", answer_generation_node)
    
    # Define edges
    workflow.set_entry_point("query_rewriting")
    workflow.add_edge("query_rewriting", "retrieval_and_reranking")
    workflow.add_edge("retrieval_and_reranking", "relevance_evaluation")
    
    # Conditional edge: retry or generate answer
    workflow.add_conditional_edges(
        "relevance_evaluation",
        should_retry_retrieval,
        {
            "retry": "retry_refinement",
            "generate_answer": "answer_generation",
        }
    )
    
    # Loop back to retrieval after refinement
    workflow.add_edge("retry_refinement", "retrieval_and_reranking")
    
    # End after answer generation
    workflow.add_edge("answer_generation", END)
    
    return workflow.compile()


# Create the graph
graph = create_agentic_rag_graph()