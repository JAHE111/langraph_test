from typing import Any, Dict, List, Tuple
import pandas as pd
from datetime import datetime
from pydantic import BaseModel, Field
from langchain_core.tools import tool
import os

class Entry(BaseModel):
    date: str
    amount: float
    category: str
    note: str = ""

class InputData(BaseModel):
    manual_entries: List[Entry] = []
    excel_file_path: str = ""
    output_html_path: str = "daily_accounting_report.html"

@tool
def daily_accounting_helper_tool(input_data: InputData) -> str:
    """
    A tool for managing and analyzing daily accounts. It supports manual entry of bills,
    uploading Excel formatted bill files, aggregating statistics by day and month,
    and analyzing the proportion of spending categories.

    Args:
        input_data (InputData): The data model containing manual entries, path to an Excel file, and the desired output HTML path.

    Returns:
        str: Path to the generated HTML report.
    """
    
    # Load data from manual entries
    if input_data.manual_entries:
        df_manual = pd.DataFrame([entry.dict() for entry in input_data.manual_entries])
    else:
        df_manual = pd.DataFrame()

    # Load data from Excel
    if input_data.excel_file_path:
        try:
            df_excel = pd.read_excel(input_data.excel_file_path)
        except Exception as e:
            return f"Failed to read Excel file: {e}"
    else:
        df_excel = pd.DataFrame()
    
    # Combine both sources
    df = pd.concat([df_manual, df_excel], ignore_index=True)
    if df.empty:
        return "No data provided."
    
    # Ensure 'date' column is in datetime format
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    
    # Data aggregation
    df['year_month'] = df['date'].dt.to_period('M')
    daily_agg = df.groupby(df['date']).agg({'amount': ['sum', 'count']}).reset_index()
    monthly_agg = df.groupby(df['year_month']).agg({'amount': ['sum', 'count']}).reset_index()
    
    # Spending category analysis
    total_spending = df[df['amount'] < 0]['amount'].sum()
    category_sums = df[df['amount'] < 0].groupby('category')['amount'].sum().abs()
    category_percentages = (category_sums / total_spending * 100).round(2)

    # Generate HTML report
    with open(input_data.output_html_path, 'w') as f:
        f.write("<html><body>")
        f.write("<h1>Daily Accounting Report</h1>")
        f.write(daily_agg.to_html(index=False))
        f.write("<h2>Monthly Aggregation</h2>")
        f.write(monthly_agg.to_html(index=False))
        f.write("<h2>Spending Category Analysis (%)</h2>")
        f.write(category_percentages.to_frame().to_html())
        f.write("</body></html>")
    
    return f"Report generated at: {os.path.abspath(input_data.output_html_path)}"