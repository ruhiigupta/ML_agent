import json
import logging
import random
import os
from typing import Dict, Any, List, Optional
from datetime import datetime
from dataclasses import dataclass
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

@dataclass
class ClusteringResult:
    """Result structure from clustering agent."""
    cohort_labels: List[int]
    cohort_descriptions: Dict[int, str]
    cluster_centers: List[List[float]]
    business_insights: Dict[int, Dict[str, Any]]


class HardcodedClusteringAgent:
    """Hardcoded clustering agent that takes input payload dictionary."""
    
    def __init__(self):
        self.logger = logging.getLogger(f"{__name__}.ClusteringAgent")
    
    def run_clustering(self, input_payload: Dict[str, Any], cohort_type: str = "macro") -> ClusteringResult:
        """
        Simulate clustering execution.
        Args:
            input_payload: Dictionary containing business_context, features, and filters
            cohort_type: 'macro' or 'micro'
        """
        business_context = input_payload.get("business_context", "")
        features = input_payload.get("features", [])
        filters = input_payload.get("filters", {})
        
        self.logger.info(f"Running {cohort_type} clustering with context: {business_context}")
        self.logger.info(f"Features: {features}")
        self.logger.info(f"Filters: {filters}")
        
        num_features = len(features)
        
        if cohort_type == "macro":
            num_clusters = 4
            data_size = 1000
            cohort_descriptions = {
                0: "High-Value Long-term Customers",
                1: "Medium-Value Regular Customers", 
                2: "Low-Value Occasional Customers",
                3: "New Customers with High Potential"
            }
            business_insights = {
                0: {"avg_clv": 5000, "retention_rate": 0.95, "segment_size": "15%", "recommended_strategy": "Premium retention programs"},
                1: {"avg_clv": 2000, "retention_rate": 0.75, "segment_size": "35%", "recommended_strategy": "Upselling and cross-selling"},
                2: {"avg_clv": 500, "retention_rate": 0.45, "segment_size": "40%", "recommended_strategy": "Engagement and value enhancement"},
                3: {"avg_clv": 1200, "retention_rate": 0.60, "segment_size": "10%", "recommended_strategy": "Onboarding optimization"}
            }
        else:  # micro
            num_clusters = 3
            data_size = 200  # Smaller data size for micro cohorts
            cohort_descriptions, business_insights = self._generate_micro_insights(business_context)
        
        cohort_labels = [random.randint(0, num_clusters - 1) for _ in range(data_size)]
        
        cluster_centers = [
            [random.uniform(0, 100) for _ in range(num_features)]
            for _ in range(num_clusters)
        ]
        
        return ClusteringResult(
            cohort_labels=cohort_labels,
            cohort_descriptions=cohort_descriptions,
            cluster_centers=cluster_centers,
            business_insights=business_insights
        )
    
    def _generate_micro_insights(self, business_context: str) -> tuple:
        """Generate micro cohort insights based on business context."""
        if "High-Value" in business_context or "premium" in business_context.lower():
            descriptions = {
                0: "Premium Product Enthusiasts",
                1: "Loyalty Program Champions", 
                2: "Early Technology Adopters"
            }
            insights = {
                0: {"preferred_category": "premium", "avg_basket": 800, "engagement_score": 9.2},
                1: {"loyalty_engagement": 0.9, "referral_rate": 0.3, "program_participation": "high"},
                2: {"new_product_adoption": 0.8, "tech_savvy": True, "innovation_interest": "high"}
            }
        elif "Medium-Value" in business_context or "regular" in business_context.lower():
            descriptions = {
                0: "Deal Seekers",
                1: "Brand Loyalists",
                2: "Occasional Upgraders"
            }
            insights = {
                0: {"discount_sensitivity": 0.8, "promotion_response": "high", "price_consciousness": "high"},
                1: {"brand_preference": "strong", "repeat_purchase": 0.7, "switching_likelihood": "low"},
                2: {"upgrade_frequency": "quarterly", "value_seeking": "moderate", "feature_adoption": "selective"}
            }
        elif "Low-Value" in business_context or "occasional" in business_context.lower():
            descriptions = {
                0: "Price-Sensitive Shoppers",
                1: "Seasonal Buyers",
                2: "Basic Service Users"
            }
            insights = {
                0: {"price_elasticity": "high", "discount_dependency": 0.9, "budget_conscious": True},
                1: {"seasonal_pattern": "holiday_focused", "bulk_buying": True, "event_driven": True},
                2: {"feature_usage": "basic", "support_needs": "minimal", "simplicity_preference": True}
            }
        else:  # New customers or default
            descriptions = {
                0: "Quick Adopters",
                1: "Cautious Explorers",
                2: "Feature Learners"
            }
            insights = {
                0: {"onboarding_speed": "fast", "feature_discovery": "high", "engagement_ramp": "steep"},
                1: {"trial_period": "extended", "support_usage": "moderate", "gradual_adoption": True},
                2: {"learning_curve": "gradual", "tutorial_completion": "high", "guidance_seeking": "frequent"}
            }
        
        return descriptions, insights
    
    def _extract_feature_count(self, query: str) -> int:
        """Extract the number of features from the query string."""
        try:
            if "Features:" in query:
                features_part = query.split("Features:")[1].split("|")[0].strip()
                features = [f.strip() for f in features_part.split(",") if f.strip()]
                feature_count = len(features)
                self.logger.info(f"Extracted {feature_count} features from query: {features}")
                return feature_count
            else:
                self.logger.warning("Could not parse features from query, using default count of 6")
                return 6
        except Exception as e:
            self.logger.error(f"Error extracting feature count: {e}, using default count of 6")
            return 6


OPEN_AI_API_KEY = os.getenv("OPENAI_API_KEY")
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, openai_api_key=OPEN_AI_API_KEY)
clustering_agent = HardcodedClusteringAgent()

MACRO_FEATURES = [
    'TOTAL_DEPOSIT_AMT',
    'TOTAL_DEPOSIT_COUNT',
    'avg_deposit_per_day',
    'max_single_day_deposit_volume',
    'p75_deposit_volume_per_day',
    'avg_gap_between_deposits',
    'num_gaps',
    'total_redeem_volume_30d',
    'total_redeem_count_30d',
    'avg_redeem_per_day',
    'max_single_day_redeem_volume',
    'p75_redeem_volume_per_day',
    'avg_gap_between_redeem',
    'num_gaps_redeem',
    'total_game_points_rummy',
    'avg_rank_achieved_points_rummy',
    'std_dev_rank_points_rummy',
    'total_game_deal',
    'avg_rank_achieved_deal',
    'std_dev_rank_deal',
    'total_game_tourney',
    'avg_rank_achieved_tourney',
    'std_dev_rank_tourney',
    'total_game_pool',
    'avg_rank_achieved_pool',
    'std_dev_rank_pool',
    'total_game_poker',
    'avg_rank_achieved_poker',
    'std_dev_rank_poker',
    'avg_wager_per_game'
]

FEATURE_DEFINITIONS = """
## Feature Definitions (Behavior & Business Impact):

**DEPOSIT FEATURES:**
- TOTAL_DEPOSIT_AMT: Cumulative cash in | Behavior: spending power/commitment | Business: Revenue ↑ (LTV proxy), lower Redeem risk
- TOTAL_DEPOSIT_COUNT: Reload frequency | Behavior: habit depth | Business: Revenue ↑, Intent ↑, buffers Redeem spikes
- avg_deposit_per_day: Typical top-ups | Behavior: spending patterns | Business: Revenue ↑, safe bonus sizing
- max_single_day_deposit_volume: Largest single load | Behavior: big session willingness | Business: Revenue ↑, watch post-big-day Redeem
- p75_deposit_volume_per_day: Upper-typical daily deposit | Behavior: comfortable high spend | Business: Revenue ↑, guides tiering/offers
- avg_gap_between_deposits: Days between deposits | Behavior: cadence regularity | Business: Intent ↓ when long, Redeem risk ↑
- num_gaps: Gap count in window | Behavior: stop-start patterns | Business: Intent ↓, trigger win-back

**REDEEM FEATURES:**
- total_redeem_volume_30d: Cumulative cash-out | Behavior: monetization exit | Business: Revenue ↓, liquidity mgmt
- total_redeem_count_30d: Cash-out frequency | Behavior: profit-taking behavior | Business: Redeem ↑, segment for retention
- avg_redeem_per_day: Typical withdrawal size | Behavior: preferred packet | Business: Redeem planning, tailor limits
- max_single_day_redeem_volume: Peak cash-out | Behavior: big drains risk | Business: Revenue ↓, consider timed bonuses
- p75_redeem_volume_per_day: Upper-typical redeem | Behavior: heavy cash-out expectation | Business: liquidity forecasting
- avg_gap_between_redeem: Days between redeems | Behavior: profit-taking rhythm | Business: Revenue stability ↑ when longer
- num_gaps_redeem: Redeem cycles count | Behavior: routine vs episodic | Business: forecast outflows, target incentives

**GAME FORMAT FEATURES:**
- total_game_points_rummy: Points/Stake format usage | Behavior: mode affinity | Business: Revenue mix planning
- avg_rank_achieved_points_rummy: Competitive outcome | Behavior: skill/fit | Business: Better rank → Intent ↑, Revenue ↑
- std_dev_rank_points_rummy: Outcome variability | Behavior: swingy vs steady | Business: High variance → excitement/tilt
- total_game_deal: Deal-format engagement | Behavior: preference breadth | Business: ROI, cross-sell pathways
- avg_rank_achieved_deal: Deal outcomes | Behavior: competence | Business: Better rank → Intent ↑, upsell potential
- std_dev_rank_deal: Deal outcome variance | Behavior: volatility tolerance | Business: CRM pacing strategies
- total_game_tourney: Tournament volume | Behavior: event-driven engagement | Business: Revenue via entry fees
- avg_rank_achieved_tourney: Tournament placement | Behavior: competitive trajectory | Business: Intent ↑, VIP funnels
- std_dev_rank_tourney: Tournament volatility | Behavior: risk appetite | Business: guardrails, bonus timing
- total_game_pool: Pool-format volume | Behavior: mode stickiness | Business: content allocation, cross-sell
- avg_rank_achieved_pool: Pool outcomes | Behavior: ability level | Business: Intent ↑ if improving, event seeding
- std_dev_rank_pool: Pool variance | Behavior: streakiness | Business: coaching vs excitement hooks
- total_game_poker: Poker usage | Behavior: cross-product breadth | Business: new revenue line, segmentation
- avg_rank_achieved_poker: Poker results | Behavior: skill level | Business: Intent ↑, higher stakes potential
- std_dev_rank_poker: Poker variance | Behavior: swing tolerance | Business: responsible-play checks

**WAGER FEATURES:**
- avg_wager_per_game: Risk per game | Behavior: risk appetite | Business: Revenue ↑ with higher sustainable wagers, watch Redeem risk
"""

macro_cohorting_prompt = ChatPromptTemplate.from_messages([
    ("system", f"""You are an expert macro cohort analyst for a gaming platform customer segmentation.
     You have been provided a clustering agent that can segement customers into clusters based on the business reuirement,
    given fetures(features on which clustering need to done) and filters(to select users base on which clustering need to be done).

Your task is to analyze the business requirement and frame a business context(that will describe in detail,the context for cohorting(based on feature defination you are provided with) to a clustering agent) for macro customer segmentation.

Each feature above has specific behavioral patterns and business impacts defined. Use these definitions to frame the business context for clustering.
{FEATURE_DEFINITIONS}


Based on the business requirement provided, you need to:
1. Provide business context for the clustering

Return your response in this exact JSON format:

{{{{"business_context": "clear business context for clustering"}}}}

Guidelines:
- Keep business context clear and specific to gaming platform needs
- Provide clear reasoning linking behavioral insights to business value"""),
    ("user", "Business requirement: {requirement}")
])

macro_analysis_chain = macro_cohorting_prompt | llm

def create_macro_input_payload(business_requirement: str) -> Dict[str, Any]:
    """
    Create input payload for macro clustering by running analysis chain and structuring the payload.
    """
    try:
        raw_response = macro_analysis_chain.invoke({"requirement": business_requirement})
        raw_content = raw_response.content if hasattr(raw_response, 'content') else str(raw_response)
        
        try:
            analysis_result = json.loads(raw_content)
            business_context = analysis_result.get("business_context", business_requirement)
        except json.JSONDecodeError:
            logging.error(f"Failed to parse macro analysis response: {raw_content}")
        
        input_payload = {
            "business_context": business_context,
            "features": MACRO_FEATURES,  
            "filters": {}  
        }
        
        return input_payload
        
    except Exception as e:
        logging.error(f"Failed to create macro input payload: {e}")
        return {
            "business_context": business_requirement,
            "features": MACRO_FEATURES,
            "filters": {}
        }

def run_macro_cohorting_with_fallback(business_requirement: str) -> Dict[str, Any]:
    """
    Main function to run macro cohorting with fallback.
    """
    try:
        input_payload = create_macro_input_payload(business_requirement)
        
        clustering_result = clustering_agent.run_clustering(input_payload, cohort_type="macro")
        
        final_result = {
            "success": True,
            "macro_cohorts": {
                "cohort_descriptions": clustering_result.cohort_descriptions,
                "business_insights": clustering_result.business_insights,
                "num_customers_segmented": len(clustering_result.cohort_labels),
                "cluster_centers": clustering_result.cluster_centers
            },
            "analysis_details": {
                "input_payload": input_payload,
                "num_features_used": len(input_payload["features"]),
                "filters_applied": input_payload["filters"]
            },
            "timestamp": datetime.now().isoformat(),
            "agent_type": "macro_cohort_chain"
        }
        
        return final_result
        
    except Exception as e:
        logging.error(f"Macro cohorting failed: {e}")
        return {
            "success": False,
            "error": f"Macro cohorting execution failed: {str(e)}",
            "business_requirement": business_requirement,
            "timestamp": datetime.now().isoformat()
        }

def run_micro_cohorting_for_macro(macro_cohort_id: int, macro_description: str, input_payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run micro cohorting for a specific macro cohort.
    Args:
        macro_cohort_id: ID of the macro cohort
        macro_description: Description of the macro cohort
        input_payload: Dictionary containing business_context, features, and filters for micro clustering
    """
    try:
        # Update business context for micro cohorting
        micro_payload = input_payload.copy()
        micro_payload["business_context"] = f"Micro segmentation for {macro_description}: {input_payload['business_context']}"
        
        # Run micro clustering
        clustering_result = clustering_agent.run_clustering(micro_payload, cohort_type="micro")
        
        return {
            "success": True,
            "macro_cohort_id": macro_cohort_id,
            "macro_description": macro_description,
            "micro_cohorts": {
                "cohort_descriptions": clustering_result.cohort_descriptions,
                "business_insights": clustering_result.business_insights,
                "num_customers_segmented": len(clustering_result.cohort_labels),
                "cluster_centers": clustering_result.cluster_centers
            },
            "micro_payload_used": micro_payload,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logging.error(f"Micro cohorting failed for macro cohort {macro_cohort_id}: {e}")
        return {
            "success": False,
            "macro_cohort_id": macro_cohort_id,
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    business_req = "Segment customers based on value and engagement for targeted marketing campaigns"
    
    result = run_macro_cohorting_with_fallback(business_req)
    
    print("Macro Cohorting Chain Results:")
    print(json.dumps(result, indent=2, default=str))
