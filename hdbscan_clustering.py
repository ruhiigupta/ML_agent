# import pandas as pd
# import os
# import warnings
# warnings.filterwarnings("ignore")

# from langchain_community.chat_models import ChatOllama
# from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
# from langchain_core.output_parsers import StrOutputParser
# from langchain.schema import SystemMessage, HumanMessage, AIMessage
# from langchain_tavily import TavilySearch
# # from cohorting_manager import SimpleCohortPromptGenerator
# import json

# class ClusteringAgent:
#     def __init__(self):
#         os.environ['TAVILY_API_KEY'] = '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'
#         self.tavily = TavilySearch(max_results=3)
#         self.llm = ChatOllama(model="qwen3:32b", temperature=0.1)
#         self.prompt = ChatPromptTemplate.from_messages([
#             ("system", "You are a smart data science assistant that helps tune clustering models."),
#             ("user", "{input}"),
#             MessagesPlaceholder(variable_name="agent_scratchpad")
#         ])

#     def tavily_wrapper(self, input: str) -> str:
#         return self.tavily.run({"query": input})

#     def invoke_manual_agent(self, input_str):
#         scratchpad = []
#         messages = self.prompt.invoke({
#             "input": input_str,
#             "agent_scratchpad": scratchpad
#         })

#         response = self.llm.invoke(messages)

#         if "Action:" in response.content:
#             lines = response.content.split("\n")
#             action_line = next((l for l in lines if l.startswith("Action:")), None)
#             input_line = next((l for l in lines if l.startswith("Action Input:")), None)

#             if action_line and input_line:
#                 tool_input = input_line.split("Action Input:")[1].strip()
#                 tool_result = self.tavily_wrapper(tool_input)

#                 scratchpad = [AIMessage(content=response.content),
#                               HumanMessage(content=f"Observation: {tool_result}")]

#                 messages = self.prompt.invoke({
#                     "input": input_str,
#                     "agent_scratchpad": scratchpad
#                 })

#                 final_response = self.llm.invoke(messages)
#                 return final_response.content

#         return response.content


# class InterpretCluster:
#     def __init__(self, agent):
#         self.input_path = 'cluster_importances.txt'
#         self.agent = agent 

#     def generate_input_prompt(self):
#         with open(self.input_path, 'r', encoding='utf-8') as f:
#             contents = f.read()

#         input_ex = (
#             'Given are the feature set along with their importance/significance ratio in the clusters in which the user data is divided.\n'
#             f'Here is info. of clusters : {contents} \n'
#             'Tasks:\n'
#             "Give each cluster a concise name (e.g. 'Big Spenders', 'Casual Low Engagement', etc. or create your own names (interpretable)\n"
#             'Write a 2-3 sentence description of what makes each cluster unique, referencing the key features and their relative importance.\n'
#             'Suggest one actionable recommendation or hypothesis to test for each cluster.'
#         )
#         return input_ex

#     def interpret_clusters(self):
#         input_prompt = self.generate_input_prompt()
#         result = self.agent.invoke_manual_agent(input_prompt)
#         return result

# import pandas as pd
# class ClusterAnalysis:
#     def __init__(self, dataset_path, n_trials, agent, threshold_score=0.5, max_iterations=5):
#         self.dataset_path = dataset_path
#         self.n_trials = n_trials
#         self.agent = agent
#         self.threshold_score = threshold_score
#         self.max_iterations = max_iterations
#         self.df = pd.read_csv(self.dataset_path)
#         self.removed_features = []

#     def request_feature_to_remove(self, feat_importance_df, corr_matrix):
#         feats = feat_importance_df.to_string(index=False)
#         print("Features:", feats)
#         corr_str = corr_matrix.to_string()
#         print("Correlation Matrix:", corr_str)
#         # generator = SimpleCohortPromptGenerator(model='gpt-4o-mini')
#         # # prompt = generator.generate_prompt(features)
#         prompt = (
#             f"Here are top features based on importance:\n{feats}\n\n"
#             f"And the correlation matrix:\n{corr_str}\n\n"
#             "Based on redundant correlations or low importance, suggest ONE feature to remove (return only the feature name with string in a list so that i can directly remove from my dataframe)."
#         )
#         response = self.agent.invoke_manual_agent(prompt)
#         print(response)
#         return response.split('</think>')[-1]

#     def cluster(self):
#         import numpy as np
#         from sklearn.compose import ColumnTransformer
#         from sklearn.preprocessing import StandardScaler, OneHotEncoder
#         from sklearn.metrics import silhouette_score
#         import optuna
#         import umap
#         import hdbscan
#         from sklearn.ensemble import RandomForestClassifier
        

#         iteration = 0
#         best_score = -1

#         df = self.df.copy()
#         while iteration < self.max_iterations:
            
#             if self.removed_features:
#                 df.drop(columns=[f'{self.removed_features}'], inplace=True, errors='ignore')
#                 print('Feature Removed.')
            
#             X = df.drop(columns=['PlayerID']).copy()
#             y = df[['PlayerID']].copy()

#             numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
#             categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

#             preprocessor = ColumnTransformer(
#                 transformers=[
#                     ("num", StandardScaler(), numeric_cols),
#                     ("cat", OneHotEncoder(sparse_output=False, drop="first"), categorical_cols),
#                 ]
#             )

#             X_scaled = preprocessor.fit_transform(X)
#             feature_names = preprocessor.get_feature_names_out(X.columns)
#             X_scaled = pd.DataFrame(X_scaled, columns=feature_names)

#             def objective(trial):
#                 with open("hyperparameter_output.json") as f:
#                     search_space = json.load(f)

#                 umap_bounds = search_space["UMAP"]
#                 hdbscan_bounds = search_space["HDBSCAN"]

#                 umap_params = {
#                     "n_neighbors": trial.suggest_int("n_neighbors", umap_bounds["n_neighbors"][0], umap_bounds["n_neighbors"][1], step=5),
#                     "min_dist": trial.suggest_float("min_dist", umap_bounds["min_dist"][0], umap_bounds["min_dist"][1], step=0.05),
#                     "n_components": trial.suggest_int("n_components", umap_bounds["n_components"][0], umap_bounds["n_components"][1]),
#                     "metric": trial.suggest_categorical("metric", umap_bounds["metric"]),
#                     "random_state": 42,
#                 }

#                 reducer = umap.UMAP(**umap_params)
#                 X_embed = reducer.fit_transform(X_scaled)

#                 hdb_params = {
#                     "min_cluster_size": trial.suggest_int("min_cluster_size", hdbscan_bounds["min_cluster_size"][0], hdbscan_bounds["min_cluster_size"][1], step=3),
#                     "min_samples": trial.suggest_int("min_samples", hdbscan_bounds["min_samples"][0], hdbscan_bounds["min_samples"][1], step=5),
#                     "metric": "euclidean",
#                     "cluster_selection_epsilon": 0.0,
#                     "core_dist_n_jobs": -1,
#                 }

#                 clusterer = hdbscan.HDBSCAN(**hdb_params)
#                 labels = clusterer.fit_predict(X_embed)

#                 n_clusters = len(np.unique(labels[labels >= 0]))
#                 if n_clusters <= 1:
#                     return -1.0

#                 sil = silhouette_score(X_embed, labels)
#                 return sil

#             study = optuna.create_study(direction="maximize")
#             study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)

#             best_score = study.best_value
#             print(f"[Iteration {iteration+1}] Silhouette Score: {best_score:.3f}")

#             if best_score >= self.threshold_score:
#                 print("Threshold reached. Finalizing.")
#                 break

#             best_params = study.best_trial.params
#             best_umap = umap.UMAP(
#                 n_neighbors=best_params["n_neighbors"],
#                 min_dist=best_params["min_dist"],
#                 n_components=best_params["n_components"],
#                 metric=best_params["metric"],
#                 random_state=42,
#             )
#             X_best_embed = best_umap.fit_transform(X_scaled)

#             best_clusterer = hdbscan.HDBSCAN(
#                 min_cluster_size=best_params["min_cluster_size"],
#                 min_samples=best_params["min_samples"],
#                 metric="euclidean",
#                 cluster_selection_epsilon=0.0,
#                 core_dist_n_jobs=-1,
#             )
#             labels = best_clusterer.fit_predict(X_best_embed)
#             X["cluster"] = labels

#             model = RandomForestClassifier()
#             model.fit(X_scaled, labels)
#             importances = model.feature_importances_

#             fi_df = pd.DataFrame()
#             fi_df['feature'] = feature_names
#             fi_df['importance'] = importances
#             fi_df.sort_values('importance', ascending=False, inplace=True)
#             print('Generating Corr. Matrix...')
#             corr_matrix = X_scaled.corr()
#             print('Requesting LLM for feature removal...')
#             to_remove = self.request_feature_to_remove(fi_df, corr_matrix)
#             print(f"[Iteration {iteration+1}] LLM suggests removing feature: {to_remove}")
#             self.removed_features.append(to_remove)

#             iteration += 1

#         output_path = 'cluster_importances.txt'
#         importances_per_cluster = {}
#         feature_cols = [c for c in X_scaled.columns if c != 'cluster']
#         X_feat = X_scaled[feature_cols].values
#         y = X["cluster"].values

#         for k in np.unique(y):
#             y_bin = (y == k).astype(int)
#             clf = RandomForestClassifier(n_estimators=200, random_state=0)
#             clf.fit(X_feat, y_bin)
#             importances_per_cluster[k] = clf.feature_importances_

#         top_features = {}
#         for k, imps in importances_per_cluster.items():
#             top_idx = np.argsort(imps)[-5:][::-1]
#             top_features[k] = [(feature_cols[i], imps[i]) for i in top_idx]

#         with open(output_path, 'w', encoding='utf-8') as f:
#             for k, feats in top_features.items():
#                 f.write(f'\nCluster {k} top 5 distinguishing features:')
#                 for name, score in feats:
#                     f.write(f'  * {name:25s} --> importance {score:.3f}')
#                 f.write('\n')

#         return fi_df


# agent = ClusteringAgent()

# df = pd.read_csv('/home/amarvaish/infigro/abhivanshgupta/ml_agent/online_gaming_behavior_dataset.csv')
# data_str = df.to_string()

# input_query = (
#     f"Given the data from an online gaming dataset : {data_str}\n"
#     "I want to use UMAP and HDBSCAN to cluster users into cohorts. "
#     "Suggest best hyperparameter RANGES (in a list , for example, [5,30]) for: \n"
#     "UMAP (keep this term in UPPERCASE only): n_neighbors, min_dist, n_components, metric\n"
#     "HDBSCAN (keep this term in UPPERCASE only): min_cluster_size, min_samples\n"
#     "Give a JSON  response (strictly) for this, so that I can clearly map those values in my process."
# )

# output = agent.invoke_manual_agent(input_query)

# import json

# output = output.split('```')
# output = output[-2].split('json')
# o_json = json.loads(output[-1])
# f_path = 'hyperparameter_output.json'
# with open(f_path, 'w') as f:
#     json.dump(o_json, f, indent=4)


# clustering_pipeline = ClusterAnalysis(
#     dataset_path='/home/amarvaish/infigro/abhivanshgupta/ml_agent/online_gaming_behavior_dataset.csv',
#     n_trials=40,
#     agent = agent,
#     threshold_score=0.8,
#     max_iterations = 5
# )
# feature_importances_df = clustering_pipeline.cluster()
# print(feature_importances_df)


# interpreter = InterpretCluster(agent=agent)
# interpretation_output = interpreter.interpret_clusters()
# print("\nCluster Interpretation:\n")
# print(interpretation_output)

import pandas as pd
import os
import warnings
warnings.filterwarnings("ignore")

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain.schema import SystemMessage, HumanMessage, AIMessage
from langchain_tavily import TavilySearch
# from cohorting_manager import SimpleCohortPromptGenerator
import json
from com import create_macro_input_payload
import os

os.environ['OPENAI_API_KEY'] = os.getenv("OPENAI_API_KEY")
business_req = "Segment customers based on value and engagement for targeted marketing campaigns"

input_payload = create_macro_input_payload(business_req)

class DataPreprocessor:
    """Class to handle data filtering and feature selection based on input payload"""
    
    def __init__(self, input_payload, outlier_method='iqr', outlier_threshold=1.5):
        self.input_payload = input_payload
        self.business_context = input_payload["business_context"]
        self.features = input_payload["features"]
        self.filters = input_payload["filters"]
        self.outlier_method = outlier_method  # 'iqr', 'zscore', 'isolation_forest'
        self.outlier_threshold = outlier_threshold
    
    def apply_filters(self, df):
        """Apply filters from input payload to dataframe"""
        filtered_df = df.copy()
        
        for filter_col, filter_range in self.filters.items():
            if filter_col in df.columns:
                # Parse range like "300 to 500" or "15 to 20"
                if " to " in filter_range:
                    min_val, max_val = map(float, filter_range.split(" to "))
                    filtered_df = filtered_df[
                        (filtered_df[filter_col] >= min_val) & 
                        (filtered_df[filter_col] <= max_val)
                    ]
                    print(f"Applied filter: {filter_col} between {min_val} and {max_val}")
                else:
                    print(f"Warning: Could not parse filter range for {filter_col}: {filter_range}")
            else:
                print(f"Warning: Filter column {filter_col} not found in dataframe")
        
        print(f"Original dataset size: {len(df)}")
        print(f"Filtered dataset size: {len(filtered_df)}")
        return filtered_df
    
    def treat_outliers(self, df):
        """
        Treat outliers in numerical columns using various methods
        Methods: 'iqr', 'zscore', 'isolation_forest'
        """
        import numpy as np
        from scipy import stats
        from sklearn.ensemble import IsolationForest
        
        df_treated = df.copy()
        numeric_cols = df_treated.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove PlayerID from numeric columns if present
        if 'USER_REF_ID' in numeric_cols:
            numeric_cols.remove('USER_REF_ID')
        
        if not numeric_cols:
            print("No numeric columns found for outlier treatment")
            return df_treated
        
        print(f"Treating outliers in columns: {numeric_cols}")
        print(f"Method: {self.outlier_method}, Threshold: {self.outlier_threshold}")
        
        outliers_removed = 0
        
        if self.outlier_method == 'iqr':
            # IQR method
            for col in numeric_cols:
                Q1 = df_treated[col].quantile(0.25)
                Q3 = df_treated[col].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - self.outlier_threshold * IQR
                upper_bound = Q3 + self.outlier_threshold * IQR
                
                outliers_mask = (df_treated[col] < lower_bound) | (df_treated[col] > upper_bound)
                outliers_count = outliers_mask.sum()
                outliers_removed += outliers_count
                
                # Option 1: Remove outliers
                df_treated = df_treated[~outliers_mask]
                
                # Option 2: Cap outliers (alternative approach)
                # df_treated[col] = np.clip(df_treated[col], lower_bound, upper_bound)
                
                print(f"  {col}: Removed {outliers_count} outliers (bounds: {lower_bound:.2f} to {upper_bound:.2f})")
        
        elif self.outlier_method == 'zscore':
            # Z-score method
            for col in numeric_cols:
                z_scores = np.abs(stats.zscore(df_treated[col]))
                outliers_mask = z_scores > self.outlier_threshold
                outliers_count = outliers_mask.sum()
                outliers_removed += outliers_count
                
                df_treated = df_treated[~outliers_mask]
                print(f"  {col}: Removed {outliers_count} outliers (z-score > {self.outlier_threshold})")
        
        elif self.outlier_method == 'isolation_forest':
            # Isolation Forest method
            iso_forest = IsolationForest(
                contamination=0.1,  # Expected proportion of outliers
                random_state=42,
                n_estimators=100
            )
            
            # Fit on all numeric columns
            outliers_pred = iso_forest.fit_predict(df_treated[numeric_cols])
            outliers_mask = outliers_pred == -1
            outliers_count = outliers_mask.sum()
            outliers_removed += outliers_count
            
            df_treated = df_treated[~outliers_mask]
            print(f"  Isolation Forest: Removed {outliers_count} outliers")
        
        print(f"Total outliers removed: {outliers_removed}")
        print(f"Dataset size after outlier treatment: {len(df_treated)} (was {len(df)})")
        
        return df_treated

    def select_features(self, df):
            """Select features from input payload plus PlayerID"""
            available_features = []
            
            # Always keep PlayerID if it exists
            if 'USER_REF_ID' in df.columns:
                available_features.append('USER_REF_ID')
            
            # Add requested features that exist in the dataframe
            for feature in self.features:
                if feature in df.columns:
                    available_features.append(feature)
                else:
                    print(f"Warning: Feature {feature} not found in dataframe")
            
            feature_df = df[available_features].copy()
            print(f"Selected features: {available_features}")
            return feature_df
    
    # def preprocess_data(self, df):
    #     """Apply filters and select features"""
    #     # Apply filters first
    #     filtered_df = self.apply_filters(df)
        
    #     # Then select features
    #     final_df = self.select_features(filtered_df)
        
    #     # Save the preprocessed dataframe
    #     output_path = 'preprocessed_clustering_data.csv'
    #     final_df.to_csv(output_path, index=False)
    #     print(f"Preprocessed data saved to: {output_path}")
        
    #     return final_df, output_path

    def preprocess_data(self, df, apply_outlier_treatment=False):

        filtered_df = self.apply_filters(df)

        if apply_outlier_treatment:
            filtered_df = self.treat_outliers(filtered_df)

        final_df = self.select_features(filtered_df)

        output_path = 'preprocessed_clustering_data.csv'
        final_df.to_csv(output_path, index=False)
        print(f"Preprocessed data saved to: {output_path}")

        return final_df, output_path


class ClusteringAgent:
    def __init__(self):
        os.environ['TAVILY_API_KEY'] = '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'
        self.tavily = TavilySearch(max_results=3)
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",  # You can change to "gpt-4" or "gpt-3.5-turbo" as needed
            temperature=0.1,
            max_tokens=2000
        )
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a smart data science assistant that helps tune clustering models."),
            ("user", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])

    def tavily_wrapper(self, input: str) -> str:
        return self.tavily.run({"query": input})

    def invoke_manual_agent(self, input_str):
        scratchpad = []
        messages = self.prompt.invoke({
            "input": input_str,
            "agent_scratchpad": scratchpad
        })

        response = self.llm.invoke(messages)

        if "Action:" in response.content:
            lines = response.content.split("\n")
            action_line = next((l for l in lines if l.startswith("Action:")), None)
            input_line = next((l for l in lines if l.startswith("Action Input:")), None)

            if action_line and input_line:
                tool_input = input_line.split("Action Input:")[1].strip()
                tool_result = self.tavily_wrapper(tool_input)

                scratchpad = [AIMessage(content=response.content),
                              HumanMessage(content=f"Observation: {tool_result}")]

                messages = self.prompt.invoke({
                    "input": input_str,
                    "agent_scratchpad": scratchpad
                })

                final_response = self.llm.invoke(messages)
                return final_response.content

        return response.content


class InterpretCluster:
    def __init__(self, agent, business_context):
        self.input_path = 'cluster_importances.txt'
        self.agent = agent 
        self.business_context = business_context

    def generate_input_prompt(self):
        with open(self.input_path, 'r', encoding='utf-8') as f:
            contents = f.read()

        input_ex = (
            f'Business Context: {self.business_context}\n\n'
            'Given are the feature set along with their importance/significance ratio in the clusters in which the user data is divided.\n'
            f'Here is info. of clusters : {contents} \n'
            'Tasks:\n'
            "Give each cluster a concise name (e.g. 'Big Spenders', 'Casual Low Engagement', etc. or create your own names (interpretable)\n"
            'Write a 2-3 sentence description of what makes each cluster unique, referencing the key features and their relative importance.\n'
            'Suggest one actionable recommendation or hypothesis to test for each cluster based on the business context provided.'
        )
        return input_ex

    def interpret_clusters(self):
        input_prompt = self.generate_input_prompt()
        result = self.agent.invoke_manual_agent(input_prompt)
        return result

import pandas as pd
# class ClusterAnalysis:
#     def __init__(self, dataset_path, n_trials, agent, business_context, threshold_score=0.5, max_iterations=5):
#         self.dataset_path = dataset_path
#         self.n_trials = n_trials
#         self.agent = agent
#         self.business_context = business_context
#         self.threshold_score = threshold_score
#         self.max_iterations = max_iterations
#         self.df = pd.read_csv(self.dataset_path)
#         self.removed_features = []

#     def request_feature_to_remove(self, feat_importance_df, corr_matrix):
#         feats = feat_importance_df.to_string(index=False)
#         print("Features:", feats)
#         corr_str = corr_matrix.to_string()
#         print("Correlation Matrix:", corr_str)
#         # generator = SimpleCohortPromptGenerator(model='gpt-4o-mini')
#         # # prompt = generator.generate_prompt(features)
#         prompt = (
#             f"Business Context: {self.business_context}\n\n"
#             f"Here are top features based on importance:\n{feats}\n\n"
#             f"And the correlation matrix:\n{corr_str}\n\n"
#             "Based on redundant correlations or low importance, and considering the business context, suggest ONE feature to remove (return only the feature name with string in a list so that i can directly remove from my dataframe)."
#         )
#         response = self.agent.invoke_manual_agent(prompt)
#         print(response)
#         return response.split('</think>')[-1]

#     def cluster(self):
#         import numpy as np
#         from sklearn.compose import ColumnTransformer
#         from sklearn.preprocessing import StandardScaler, OneHotEncoder
#         from sklearn.metrics import silhouette_score
#         import optuna
#         import umap
#         import hdbscan
#         from sklearn.ensemble import RandomForestClassifier
        

#         iteration = 0
#         best_score = -1

#         df = self.df.copy()
#         while iteration < self.max_iterations:
            
#             if self.removed_features:
#                 df.drop(columns=[f'{self.removed_features}'], inplace=True, errors='ignore')
#                 print('Feature Removed.')
            
#             X = df.drop(columns=['USER_REF_ID']).copy()
#             y = df[['USER_REF_ID']].copy()

#             numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
#             categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

#             preprocessor = ColumnTransformer(
#                 transformers=[
#                     ("num", StandardScaler(), numeric_cols),
#                     ("cat", OneHotEncoder(sparse_output=False, drop="first"), categorical_cols),
#                 ]
#             )

#             X_scaled = preprocessor.fit_transform(X)
#             feature_names = preprocessor.get_feature_names_out(X.columns)
#             X_scaled = pd.DataFrame(X_scaled, columns=feature_names)

#             def objective(trial):
#                 with open("hyperparameter_output.json") as f:
#                     search_space = json.load(f)

#                 umap_bounds = search_space["UMAP"]
#                 hdbscan_bounds = search_space["HDBSCAN"]

#                 umap_params = {
#                     "n_neighbors": trial.suggest_int("n_neighbors", umap_bounds["n_neighbors"][0], umap_bounds["n_neighbors"][1], step=5),
#                     "min_dist": trial.suggest_float("min_dist", umap_bounds["min_dist"][0], umap_bounds["min_dist"][1], step=0.05),
#                     "n_components": trial.suggest_int("n_components", umap_bounds["n_components"][0], umap_bounds["n_components"][1]),
#                     "metric": trial.suggest_categorical("metric", umap_bounds["metric"]),
#                     "random_state": 42,
#                 }

#                 reducer = umap.UMAP(**umap_params)
#                 X_embed = reducer.fit_transform(X_scaled)

#                 hdb_params = {
#                     "min_cluster_size": trial.suggest_int("min_cluster_size", hdbscan_bounds["min_cluster_size"][0], hdbscan_bounds["min_cluster_size"][1], step=3),
#                     "min_samples": trial.suggest_int("min_samples", hdbscan_bounds["min_samples"][0], hdbscan_bounds["min_samples"][1], step=5),
#                     "metric": "euclidean",
#                     "cluster_selection_epsilon": 0.0,
#                     "core_dist_n_jobs": -1,
#                 }

#                 clusterer = hdbscan.HDBSCAN(**hdb_params)
#                 labels = clusterer.fit_predict(X_embed)

#                 n_clusters = len(np.unique(labels[labels >= 0]))
#                 if n_clusters <= 1:
#                     return -1.0

#                 sil = silhouette_score(X_embed, labels)
#                 return sil

#             study = optuna.create_study(direction="maximize")
#             study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)

#             best_score = study.best_value
#             print(f"[Iteration {iteration+1}] Silhouette Score: {best_score:.3f}")

#             if best_score >= self.threshold_score:
#                 print("Threshold reached. Finalizing.")
#                 break

#             best_params = study.best_trial.params
#             best_umap = umap.UMAP(
#                 n_neighbors=best_params["n_neighbors"],
#                 min_dist=best_params["min_dist"],
#                 n_components=best_params["n_components"],
#                 metric=best_params["metric"],
#                 random_state=42,
#             )
#             X_best_embed = best_umap.fit_transform(X_scaled)

#             best_clusterer = hdbscan.HDBSCAN(
#                 min_cluster_size=best_params["min_cluster_size"],
#                 min_samples=best_params["min_samples"],
#                 metric="euclidean",
#                 cluster_selection_epsilon=0.0,
#                 core_dist_n_jobs=-1,
#             )
#             labels = best_clusterer.fit_predict(X_best_embed)
#             X_scaled["cluster"] = labels

#             model = RandomForestClassifier()
#             model.fit(X_scaled, labels)
#             importances = model.feature_importances_

#             fi_df = pd.DataFrame()
#             fi_df['feature'] = feature_names
#             fi_df['importance'] = importances
#             fi_df.sort_values('importance', ascending=False, inplace=True)
#             print('Generating Corr. Matrix...')
#             corr_matrix = X_scaled.corr()
#             print('Requesting LLM for feature removal...')
#             to_remove = self.request_feature_to_remove(fi_df, corr_matrix)
#             print(f"[Iteration {iteration+1}] LLM suggests removing feature: {to_remove}")
#             self.removed_features.append(to_remove)

#             iteration += 1

#         output_path = 'cluster_importances.txt'
#         importances_per_cluster = {}
#         feature_cols = [c for c in X_scaled.columns if c != 'cluster']
#         X_feat = X_scaled[feature_cols].values
#         y = X_scaled["cluster"].values

#         for k in np.unique(y):
#             y_bin = (y == k).astype(int)
#             clf = RandomForestClassifier(n_estimators=200, random_state=0)
#             clf.fit(X_feat, y_bin)
#             importances_per_cluster[k] = clf.feature_importances_

#         top_features = {}
#         for k, imps in importances_per_cluster.items():
#             top_idx = np.argsort(imps)[-5:][::-1]
#             top_features[k] = [(feature_cols[i], imps[i]) for i in top_idx]

#         with open(output_path, 'w', encoding='utf-8') as f:
#             for k, feats in top_features.items():
#                 f.write(f'\nCluster {k} top 5 distinguishing features:')
#                 for name, score in feats:
#                     f.write(f'  * {name:25s} --> importance {score:.3f}')
#                 f.write('\n')

#         return fi_df

class ClusterAnalysis:
    def __init__(self, dataset_path, n_trials, agent, business_context, threshold_score=0.5, max_iterations=5):
        self.dataset_path = dataset_path
        self.n_trials = n_trials
        self.agent = agent
        self.business_context = business_context
        self.threshold_score = threshold_score
        self.max_iterations = max_iterations
        self.df = pd.read_csv(self.dataset_path)
        self.removed_features = []

    def request_feature_to_remove(self, feat_importance_df, corr_matrix):
        feats = feat_importance_df.to_string(index=False)
        print("Features:", feats)
        corr_str = corr_matrix.to_string()
        print("Correlation Matrix:", corr_str)
        # generator = SimpleCohortPromptGenerator(model='gpt-4o-mini')
        # # prompt = generator.generate_prompt(features)
        prompt = (
            f"Business Context: {self.business_context}\n\n"
            f"Here are top features based on importance:\n{feats}\n\n"
            f"And the correlation matrix:\n{corr_str}\n\n"
            "Based on redundant correlations or low importance, and considering the business context, suggest ONE feature to remove (return only the feature name with string in a list so that i can directly remove from my dataframe)."
        )
        response = self.agent.invoke_manual_agent(prompt)
        print(response)
        return response.split('</think>')[-1]

    def cluster(self):
        import numpy as np
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import StandardScaler, OneHotEncoder
        from sklearn.metrics import silhouette_score
        import optuna
        import umap
        import hdbscan
        from sklearn.ensemble import RandomForestClassifier
        

        iteration = 0
        best_score = -1
        final_labels = None
        final_X_scaled = None

        df = self.df.copy()
        
        # Determine ID column name (handle both PlayerID and USER_REF_ID)
        id_col = None
        if 'PlayerID' in df.columns:
            id_col = 'PlayerID'
        elif 'USER_REF_ID' in df.columns:
            id_col = 'USER_REF_ID'
        else:
            print("Warning: No ID column found (PlayerID or USER_REF_ID)")
            id_col = df.columns[0]  # Use first column as ID
        
        while iteration < self.max_iterations:
            
            if self.removed_features:
                df.drop(columns=self.removed_features, inplace=True, errors='ignore')
                print(f'Features Removed: {self.removed_features}')
                # Clear removed features to avoid re-removing
                self.removed_features = []
            
            X = df.drop(columns=[id_col]).copy()
            user_ids = df[[id_col]].copy()

            numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
            categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num", StandardScaler(), numeric_cols),
                    ("cat", OneHotEncoder(sparse_output=False, drop="first"), categorical_cols),
                ]
            )

            X_scaled = preprocessor.fit_transform(X)
            feature_names = preprocessor.get_feature_names_out(X.columns)
            X_scaled = pd.DataFrame(X_scaled, columns=feature_names)

            def objective(trial):
                with open("hyperparameter_output.json") as f:
                    search_space = json.load(f)

                umap_bounds = search_space["UMAP"]
                hdbscan_bounds = search_space["HDBSCAN"]

                umap_params = {
                    "n_neighbors": trial.suggest_int("n_neighbors", umap_bounds["n_neighbors"][0], umap_bounds["n_neighbors"][1], step=5),
                    "min_dist": trial.suggest_float("min_dist", umap_bounds["min_dist"][0], umap_bounds["min_dist"][1], step=0.05),
                    "n_components": trial.suggest_int("n_components", umap_bounds["n_components"][0], umap_bounds["n_components"][1]),
                    "metric": trial.suggest_categorical("metric", umap_bounds["metric"]),
                    "random_state": 42,
                }

                reducer = umap.UMAP(**umap_params)
                X_embed = reducer.fit_transform(X_scaled)

                hdb_params = {
                    "min_cluster_size": trial.suggest_int("min_cluster_size", hdbscan_bounds["min_cluster_size"][0], hdbscan_bounds["min_cluster_size"][1], step=3),
                    "min_samples": trial.suggest_int("min_samples", hdbscan_bounds["min_samples"][0], hdbscan_bounds["min_samples"][1], step=5),
                    "metric": "euclidean",
                    "cluster_selection_epsilon": 0.0,
                    "core_dist_n_jobs": -1,
                }

                clusterer = hdbscan.HDBSCAN(**hdb_params)
                labels = clusterer.fit_predict(X_embed)

                n_clusters = len(np.unique(labels[labels >= 0]))
                if n_clusters <= 1:
                    return -1.0

                sil = silhouette_score(X_embed, labels)
                return sil

            study = optuna.create_study(direction="maximize")
            study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)

            best_score = study.best_value
            print(f"[Iteration {iteration+1}] Silhouette Score: {best_score:.3f}")

            # Get final clustering results with best parameters
            best_params = study.best_trial.params
            best_umap = umap.UMAP(
                n_neighbors=best_params["n_neighbors"],
                min_dist=best_params["min_dist"],
                n_components=best_params["n_components"],
                metric=best_params["metric"],
                random_state=42,
            )
            X_best_embed = best_umap.fit_transform(X_scaled)

            best_clusterer = hdbscan.HDBSCAN(
                min_cluster_size=best_params["min_cluster_size"],
                min_samples=best_params["min_samples"],
                metric="euclidean",
                cluster_selection_epsilon=0.0,
                core_dist_n_jobs=-1,
            )
            labels = best_clusterer.fit_predict(X_best_embed)
            
            # Store final results
            final_labels = labels
            final_X_scaled = X_scaled.copy()

            if best_score >= self.threshold_score:
                print("Threshold reached. Finalizing.")
                break

            # Feature importance analysis for next iteration
            model = RandomForestClassifier()
            model.fit(X_scaled, labels)
            importances = model.feature_importances_

            fi_df = pd.DataFrame()
            fi_df['feature'] = feature_names
            fi_df['importance'] = importances
            fi_df.sort_values('importance', ascending=False, inplace=True)
            print('Generating Corr. Matrix...')
            corr_matrix = X_scaled.corr()
            print('Requesting LLM for feature removal...')
            to_remove = self.request_feature_to_remove(fi_df, corr_matrix)
            print(f"[Iteration {iteration+1}] LLM suggests removing feature: {to_remove}")
            
            # Clean the feature name and add to removal list
            if isinstance(to_remove, str):
                to_remove = to_remove.strip('[]"\'')
                self.removed_features.append(to_remove)

            iteration += 1

        # Final cluster analysis using the best results
        output_path = 'cluster_importances.txt'
        importances_per_cluster = {}
        feature_cols = final_X_scaled.columns.tolist()
        X_feat = final_X_scaled.values
        cluster_labels = final_labels

        for k in np.unique(cluster_labels):
            if k >= 0:  # Skip noise points (-1)
                y_bin = (cluster_labels == k).astype(int)
                clf = RandomForestClassifier(n_estimators=200, random_state=0)
                clf.fit(X_feat, y_bin)
                importances_per_cluster[k] = clf.feature_importances_

        top_features = {}
        for k, imps in importances_per_cluster.items():
            top_idx = np.argsort(imps)[-5:][::-1]
            top_features[k] = [(feature_cols[i], imps[i]) for i in top_idx]

        with open(output_path, 'w', encoding='utf-8') as f:
            for k, feats in top_features.items():
                f.write(f'\nCluster {k} top 5 distinguishing features:\n')
                for name, score in feats:
                    f.write(f'  * {name:25s} --> importance {score:.3f}\n')
                f.write('\n')

        # Return final feature importance dataframe
        model = RandomForestClassifier()
        model.fit(final_X_scaled, final_labels)
        importances = model.feature_importances_

        fi_df = pd.DataFrame()
        fi_df['feature'] = feature_cols
        fi_df['importance'] = importances
        fi_df.sort_values('importance', ascending=False, inplace=True)

        # Save final clustering results
        results_df = user_ids.copy()
        results_df['cluster'] = final_labels
        results_df.to_csv('final_clustering_results.csv', index=False)
        print(f"Final clustering results saved to: final_clustering_results.csv")

        return fi_df

# Main execution
agent = ClusteringAgent()

print("Step 1: Loading and preprocessing data...")
original_df = pd.read_csv('/home/amarvaish/infigro/abhivanshgupta/ml_agent/user_behavior_macro_features_test_v1_202507302039.csv')

preprocessor = DataPreprocessor(
    input_payload, 
    outlier_method='iqr',  # Options: 'iqr', 'zscore', 'isolation_forest'
    outlier_threshold=1.5  
)

processed_df, processed_data_path = preprocessor.preprocess_data(
    original_df, 
    apply_outlier_treatment=True 
)

print("\nStep 2: Generating hyperparameter suggestions...")
data_str = processed_df.to_string()

input_query = (
    f"Given the preprocessed data from an online gaming dataset : {data_str}\n"
    f"Business Context: {input_payload['business_context']}\n"
    "I want to use UMAP and HDBSCAN to cluster users into cohorts. "
    "Suggest best hyperparameter RANGES (in a list , for example, [5,30]) for: \n"
    "UMAP (keep this term in UPPERCASE only): n_neighbors, min_dist, n_components, metric\n"
    "HDBSCAN (keep this term in UPPERCASE only): min_cluster_size, min_samples\n"
    "Give a JSON  response (strictly) for this, so that I can clearly map those values in my process."
)

output = agent.invoke_manual_agent(input_query)

import json

# output = output.split('\n')
# print(output)
# output = output[-2].split('json')
# print(output)
# o_json = json.loads(output[-1])


output = output.split('```')
output = output[-2].split('json')
o_json = json.loads(output[-1])
f_path = 'hyperparameter_output.json'

with open(f_path, 'w') as f:
    json.dump(o_json, f, indent=4)

# Step 3: Run clustering analysis
print("\nStep 3: Running clustering analysis...")
clustering_pipeline = ClusterAnalysis(
    dataset_path=processed_data_path,  # Use preprocessed data path
    n_trials=40,
    agent=agent,
    business_context=input_payload['business_context'],  # Pass business context
    threshold_score=0.8,
    max_iterations=5
)
feature_importances_df = clustering_pipeline.cluster()
print(feature_importances_df)

# Step 4: Interpret clusters with business context
print("\nStep 4: Interpreting clusters...")
interpreter = InterpretCluster(agent=agent, business_context=input_payload['business_context'])
interpretation_output = interpreter.interpret_clusters()
print("\nCluster Interpretation:\n")
print(interpretation_output)