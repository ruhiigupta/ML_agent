import pandas as pd
import ollama
import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
from pydantic import BaseModel
from typing import List
from sklearn.preprocessing import PowerTransformer
import umap 
from kmodes.kprototypes import KPrototypes
from sklearn.preprocessing import PowerTransformer
import gower
from sklearn.metrics import silhouette_score
from langchain.tools import Tool
import getpass
import os
from langchain.agents import initialize_agent, AgentType
from langchain_community.chat_models import ChatOllama
from langchain_tavily import TavilySearch
from langchain.memory import ConversationSummaryBufferMemory, ConversationBufferMemory, CombinedMemory
from langchain.memory import VectorStoreRetrieverMemory
from langchain.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain.callbacks.manager import CallbackManager


streaming_handler = StreamingStdOutCallbackHandler()
cb_manager = CallbackManager([streaming_handler])

# TAVILY_API_KEY ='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'
# def __set_if_undefined(var:str):
#     if not os.environ.get(var):
#         os.environ[var]=getpass.getpass(f'Please provide your {var}')

# __set_if_undefined('TAVILY_API_KEY')
os.environ['TAVILY_API_KEY'] = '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'


gaming_data = pd.read_csv('/home/amarvaish/infigro/abhivanshgupta/ml_agent/online_gaming_behavior_dataset.csv')

# num_features = ['Age','PlayTimeHours','InGamePurchases','SessionsPerWeek','AvgSessionDurationMinutes','PlayerLevel','AchievementsUnlocked']
# cat_features = ['Gender','Location','GameGenre','GameDifficulty','EngagementLevel']

embeddings = OllamaEmbeddings(
    model='qwen3:32b'
)
persist_dir = "./memory_chroma"
# vectordb = Chroma(
#     collection_name="clustering_agent_memory",
#     persist_directory=persist_dir,
#     embedding_function=embeddings,
# )
# vectordb.persist()

# vector_memory = VectorStoreRetrieverMemory(
#     vectorstore=vectordb,
#     memory_key="long_term_history", 
#     input_key="input",                 
#     retriever=vectordb.as_retriever(
#         search_kwargs={"k": 2}   
#     ),
# )
chat_memory = ConversationBufferMemory(
    memory_key="chat_history",
    input_key="input",
    return_messages=True,
)

tavily = TavilySearch(max_results=3)

def tavily_wrapper(query: str) -> str:
    return tavily.run({"query": query})

tavily_tool = Tool(
    name="web_search",
    func=tavily_wrapper,
    description="Use this tool to search the web for recent or factual information."
)

llm = ChatOllama(model="qwen3:32b", temperature=0.1, streaming = True, callback_manager=cb_manager)
# memory = CombinedMemory(memories=[chat_memory, vector_memory])
# memory = ConversationBufferMemory(
#     llm=llm,

#     memory_key="chat_history",      
#     input_key="input" ,
#     return_messages=True
#     # summary_key = 'summary',         
#     # summary_template = "The agent has already removed these features : {chat_history}"           
# )



web_search = TavilySearch(max_results=3)
tools = [web_search]

agent = initialize_agent(
    tools=[tavily_tool],
    llm=llm,
    streaming = True,
    agent=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION,
    memory =chat_memory,
    callback_manager=cb_manager,
    verbose=True,
    handle_parsing_errors=True,
)
# response = agent.run(
#     "Analyze my clustering results: features used were:/n"
#     "Numerical Features: ['Age','PlayTimeHours','InGamePurchases','SessionsPerWeek','AvgSessionDurationMinutes','PlayerLevel','AchievementsUnlocked', ], and Categorical Features : ['Gender','Location','GameGenre','GameDifficulty','EngagementLevel'];/n"
#     "silhouette score was 0.1536. Which features can be removed?/n"
#     "Strictly give only the results , ONLY Features to remove. NO extra text./n"
#     ""
# )

it=1
def clustering(dataset):
    kprot_data = dataset
    for c in dataset.select_dtypes(exclude='object').columns:
        pt = PowerTransformer()
        kprot_data[c]= pt.fit_transform(np.array(kprot_data[c]).reshape(-1,1))

    categorical_columns = np.where(dataset.dtypes=='object')[0].tolist()
    print('Initialising Clustering...')
    kproto = KPrototypes(n_clusters = 2, init ='Cao', n_jobs =-1, max_iter = 150, gamma= 5)
    clusters = kproto.fit_predict(kprot_data, categorical=categorical_columns)
    print('Clustering is done. Calculating Gower Matrix...')
    if it==1:
        gower_dist_matrix = np.load('/home/amarvaish/infigro/abhivanshgupta/ml_agent/gower_dist_matrix.npy')
    else:
        gower_dist_matrix = gower.gower_matrix(dataset)
    print('Calculating Silhoutte Score...')
    sil_score = silhouette_score(gower_dist_matrix, clusters, metric='precomputed')
    print('Silhoutte Score in this iteration :',sil_score)
    return sil_score


threshold = 0.3
dataset = gaming_data
sil_score = clustering(dataset)

while sil_score< threshold:
    it+=1
    num_features = dataset.select_dtypes(exclude='object')
    num_features = num_features.columns.tolist()

    cat_features = dataset.select_dtypes(include='object')
    cat_features = cat_features.columns.tolist()

    print('Inferencing our agent...')
    prompt = (
        f"Analyze my clustering results,Features used were\n"
        f"Numerical Features: {num_features}\n"
        f"Categorical Features: {cat_features}\n"
        f"Silhouette score was {sil_score}\n"
        f"Which one feature can be removed?\n"
        'Think upon it in detail.'
        f"Give ONLY the name of feature without gap, once done, stop.DO no think if it is invalid or incomplete response. But if you think, feature removal cannot better my things, STOP and say CANNOT REMOVE.\n"
        "Do not give the feature again which you have already given in previous iterations."
    )

    response = agent.run(
        prompt
    )
    # memory.save_context({"input": prompt}, {"output": response})

    fr_list = response.split(',')
    print('Got the response. Removing the features...')

    dataset = dataset.drop(fr_list,axis=1)
    print('Re-Clustering process initiated.')

    sil_score = clustering(dataset)
    