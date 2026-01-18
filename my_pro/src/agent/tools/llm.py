"""LLM tool for intelligent agent.

Provides Qwen model as a callable tool for question answering.
"""

import os
import requests
from typing import List, Dict

from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# Load environment variables with UTF-8 encoding
load_dotenv(encoding="utf-8")

# Configure Qwen LLM (without search, we'll use dedicated search tool)
llm = ChatOpenAI(
    model=os.getenv("QWEN_MODEL", "qwen-max"),
    base_url=os.getenv("DASHSCOPE_BASE_URL"),
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    streaming=True,
)


def baidu_search(query: str, num_results: int = 5) -> str:
    """Perform Baidu search and return results.
    
    Args:
        query: Search query
        num_results: Number of results to return
        
    Returns:
        str: Formatted search results
    """
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        
        url = f"https://baike.baidu.com/search?word={requests.utils.quote(query)}"
        print(f"[DEBUG] 请求URL: {url}")
        
        response = requests.get(url, headers=headers, timeout=10)
        response.encoding = 'utf-8'
        print(f"[DEBUG] 响应状态码: {response.status_code}")
        
        if response.status_code == 200:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # 收集页面中所有的class名称
            print(f"[DEBUG] 分析页面中的所有class...")
            all_classes = set()
            for tag in soup.find_all(True):
                if tag.get('class'):
                    for cls in tag.get('class'):
                        all_classes.add(cls)
            
            print(f"[DEBUG] 页面中出现的class（前50个）:")
            for idx, cls in enumerate(list(all_classes)[:50]):
                print(f"  - {cls}")
            
            # 尝试多种可能的选择器
            selectors = [
                ('div', 'result'),
                ('div', 'c-container'),
                ('div', 'result-op'),
                ('div', 'c-result'),
            ]
            
            result_divs = []
            for tag, cls in selectors:
                result_divs = soup.find_all(tag, class_=cls)
                print(f"[DEBUG] 尝试 {tag}.{cls}: 找到 {len(result_divs)} 个元素")
                if len(result_divs) > 0:
                    break
            
            # 如果还是找不到，尝试直接查找包含链接的div
            if len(result_divs) == 0:
                print(f"[DEBUG] 尝试查找包含链接的div...")
                all_divs = soup.find_all('div')
                for div in all_divs:
                    if div.find('a') and div.find('a').get('href'):
                        result_divs.append(div)
                print(f"[DEBUG] 找到 {len(result_divs)} 个包含链接的div")
            
            results = []
            for idx, result in enumerate(result_divs[:num_results]):
                print(f"\n[DEBUG] 处理第 {idx+1} 个结果...")
                print(f"[DEBUG] 元素的class: {result.get('class')}")
                
                # 查找标题 - 尝试多种方式
                title_tag = result.find('h3') or result.find('a')
                if title_tag:
                    title = title_tag.get_text(strip=True)
                else:
                    # 尝试查找所有文本
                    title = result.get_text(strip=True)[:100]
                
                # 查找摘要 - 尝试所有可能的div/span
                abstract = ""
                for tag in result.find_all(['div', 'span']):
                    text = tag.get_text(strip=True)
                    if len(text) > 20 and len(text) < 300:  # 摘要通常在这个长度范围
                        abstract = text
                        break
                
                if not abstract:
                    abstract = "无摘要"
                
                if title:
                    print(f"[DEBUG] 标题: {title[:80]}...")
                    print(f"[DEBUG] 摘要: {abstract[:80]}...")
                    results.append(f"标题: {title}\n摘要: {abstract}")
            
            if results:
                print(f"\n[DEBUG] 成功提取 {len(results)} 个结果")
                return "\n\n".join(results)
            else:
                print(f"[DEBUG] 未能提取结构化结果")
                # 返回页面的纯文本内容
                text_content = soup.get_text()[:1000]
                return f"搜索 '{query}' 未找到结构化结果\n\n页面文本片段:\n{text_content}"
        else:
            return f"搜索请求失败，状态码: {response.status_code}"
            
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        print(f"[DEBUG] 异常详情:\n{error_detail}")
        return f"搜索出错: {str(e)}"


@tool
def web_search_tool(query: str) -> str:
    """Search the internet using Baidu for current information.
    
    This tool uses Baidu to search the web for up-to-date information.
    Use this when you need real-time data, recent news, or current events.
    
    Args:
        query: The search query to look up on the internet
        
    Returns:
        str: Search results from Baidu
        
    Example:
        >>> web_search_tool("2026年最新AI新闻")
        "Recent developments in AI..."
    """
    return baidu_search(query)


@tool
def qwen_qa_tool(question: str) -> str:
    """Use Qwen model for question answering.
    
    This tool provides access to Alibaba Cloud's Qwen AI model for 
    answering questions, providing information, and general conversation.
    
    Args:
        question: The question or prompt to send to the Qwen model
        
    Returns:
        str: The model's response to the question
        
    Example:
        >>> qwen_qa_tool("What is the capital of China?")
        "The capital of China is Beijing."
    """
    response = llm.invoke(question)
    return response.content


@tool
def qwen_with_search_tool(question: str) -> str:
    """Answer questions using Qwen model with Baidu search.
    
    This tool first rewrites the question to optimize for search,
    then searches Baidu for relevant information,
    and finally uses Qwen model to synthesize an answer based on search results.
    
    Args:
        question: The question that requires current information
        
    Returns:
        str: Comprehensive answer based on search results and AI reasoning
        
    Example:
        >>> qwen_with_search_tool("今天AI领域有什么新进展？")
        "Based on recent news..."
    """
    try:
        # Step 1: Use LLM to rewrite the question into better search keywords
        print(f"[DEBUG] 原始问题: {question}")
        rewrite_prompt = f"""请你作为文娱领域的问题解析专家，完成对用户搜索输入的结构化拆解，输出以下4个核心字段：
1. 核心实体：用户问题中涉及的人物、奖项、事件等关键对象（必填）；
2. 核心需求：用户真实意图（如“真伪判断”“信息查询”“关系确认”，必填）；
3. 衍生需求：为满足核心需求，必须补充查询的关联信息（即“要回答原始问题，得先知道什么”，必填）；
4. 约束条件：时间、信源、领域等限制（如无则填“无”）。

问题: {question}

改写 问题:"""
        
        rewrite_response = llm.invoke(rewrite_prompt)
        search_query = rewrite_response.content.strip()
        print(f"[DEBUG] 重写后的搜索词: {search_query}")
        
        # Step 2: Search Baidu with optimized query
        search_results = baidu_search(search_query)
        
        # Step 3: Use LLM to synthesize answer
        prompt = f"""根据以下搜索结果回答问题。

原始问题: {question}

搜索结果:
{search_results}

请基于搜索结果提供准确、全面的答案:"""
        
        response = llm.invoke(prompt)
        return response.content
    except Exception as e:
        # Fallback to direct LLM if search fails
        print(f"[DEBUG] 搜索失败，使用直接LLM回答: {str(e)}")
        response = llm.invoke(question)
        return f"[搜索不可用，直接回答] {response.content}"


@tool
def qwen_chat_tool(message: str, context: str = "") -> str:
    """Chat with Qwen model with optional context.
    
    This tool allows for conversational interactions with the Qwen model,
    optionally providing context for more coherent responses.
    
    Args:
        message: The user's message or question
        context: Optional context from previous conversation or background information
        
    Returns:
        str: The model's response
        
    Example:
        >>> qwen_chat_tool("Tell me more", context="We were discussing AI")
        "AI, or Artificial Intelligence, refers to..."
    """
    if context:
        prompt = f"Context: {context}\n\nUser: {message}"
    else:
        prompt = message
    
    response = llm.invoke(prompt)
    return response.content


if __name__ == "__main__":
    # Test the search and LLM integration
    print("Testing qwen_with_search_tool...\n")
    result = qwen_with_search_tool.invoke({"question": "判断这个信息是否属实：孙俪在2025年获得百花奖最佳女主角"})
    print(result)
