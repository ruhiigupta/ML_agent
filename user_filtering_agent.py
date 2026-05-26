
#make input function to be invoked by another agent taking input as filters , bussiness cntext, features
#take filters in this layer generate code to extract filetered users from db  ( PRIORITY)
#make the prompt of clustering agent more correlation matrix rich (to analyse it ) and pass businees context given by another agent (stored in the input function)

from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import List
import os
from dotenv import load_dotenv

load_dotenv()

class SimpleCohortPromptGenerator:

    
    def __init__(self, model="gpt-4o-mini", temperature=0.1):
     
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment. Please check your .env file.")

        self.llm = ChatOpenAI(model_name=model, temperature=temperature, openai_api_key=api_key)

        self.prompt_template = PromptTemplate(
            input_variables=["feature_list"],
            template="""
You are an expert data scientist specializing in customer cohort analysis. 

Given this list of features, create a comprehensive prompt for a cohorting agent to analyze these features and suggest which ones should be removed for effective customer cohort analysis.

FEATURES:
{feature_list}

Generate a detailed prompt that instructs a cohorting agent to:
1. Analyze each feature for cohort analysis relevance
2. Identify features that should be removed and provide clear reasoning
3. Consider feature quality, redundancy, and cohort discrimination power
4. Focus on behavioral features that track customer evolution over time
5. Prioritize features that enable actionable business insights

The prompt should be specific, actionable, and focused on cohort analysis best practices.

GENERATED COHORTING AGENT PROMPT:
"""
        )
        
        self.output_parser = StrOutputParser()
        self.chain = self.prompt_template | self.llm | self.output_parser
    
    def generate_prompt(self, features: List[str]) -> str:
        feature_list = "\n".join([f"- {feature}" for feature in features])
        result = self.chain.invoke({"feature_list": feature_list})
        return result.strip()


def create_cohort_prompt(features: List[str], model: str = "gpt-4o-mini") -> str:
    generator = SimpleCohortPromptGenerator(model=model)
    prompt = generator.generate_prompt(features)
    print(prompt)
    return prompt


if __name__ == "__main__":
    sample_features = [
        "customer_id", "signup_date", "first_purchase_date", "last_purchase_date",
        "total_purchases", "total_spent", "average_order_value", "days_since_last_purchase",
        "customer_lifetime_value", "number_of_logins", "last_login_date", "email_open_rate",
        "click_through_rate", "customer_segment", "loyalty_program_status", "referral_source",
        "preferred_device", "payment_method", "shipping_region", "number_of_items_returned",
        "net_promoter_score", "support_ticket_count", "subscription_status",
        "subscription_tier", "discount_usage_rate"
    ]

    create_cohort_prompt(sample_features)
