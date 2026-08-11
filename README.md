# SNA-3
Creating graph for visualization

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import os, joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (mean_squared_error, r2_score, mean_absolute_error,
                             silhouette_score, roc_auc_score, roc_curve)

os.makedirs("plots", exist_ok=True)


plt.rcParams["figure.dpi"] = 110
plt.rcParams["font.size"] = 10



print("All libraries loaded. Folders 'plots' and 'data' are ready.")


people= pd.read_csv("data/accra_contacts_people.csv")
edges= pd.read_csv("data/accra_contacts_edges.csv")

print(people.head())
print(edges.tail())


G=nx.from_pandas_edgelist(
    edges,
    source="person_a",
    target="person_b"
)

print("Edges in graph:", G.number_of_edges())
print("Nodes in graph:", G.number_of_nodes())


attribute =people.set_index("person_id").to_dict("index")
nx.set_node_attributes(G,attribute)


print(G.nodes[160])



print("Network Summary")

print("Density                                         :", round(nx.density(G), 4))
print("Average Path Length                             :", round(nx.average_shortest_path_length(G), 2))
print("Traced Contacts (Edges)                         :", G.number_of_edges())
print("Average contacts each                           :", round(np.mean([d for _, d in G.degree()]), 2))
print("Most contacts by a person                       :", max(d for _, d in G.degree()))
print("Min contacts by a person                        :", min(d for _, d in G.degree()))
print("Diameter                                        :", nx.diameter(G))
print("Clustering                                      :", round(nx.average_clustering(G), 3))



#Ploting a graph with Labels. The label uses the colours of the districts to colour the nodes the graph 
#spread the layout so the clumps are easy to see (higher k value= more space)

pos =nx.spring_layout(G, k=1.1, iterations=400)
districts=["Ablekuma", "Ayawaso", "Okaikwei", "Ashiedu Keteke", "La Dade-Kotopon", "Tema West"]
district_colors=dict(zip(districts,
                         ["#B85042","#2C7873","#DB9617", "#6E8c7b","#6E8CFB","#9B59B6"]))
node_cols=[district_colors[G.nodes[n]["district"]] for n in G.nodes()]
node_sizes=[30 + 14 * G.degree(n) for n in G.nodes] # an addition function to makes the nodes with more contacts bigger 


plt.figure(figsize=(11,8))
nx.draw_networkx_edges(G, pos, alpha=0.18, width=0.7)
nx.draw_networkx_nodes(G, pos, node_color=node_cols, node_size=node_sizes, edgecolors="white", linewidths=0.6)
handles=[plt.Line2D([0],[0], marker="o", color="w", label=d,
                    markerfacecolor=c , markersize=9) for d, c in district_colors.items()] # Handles is a function for crating the legend. You define where you wnat the legend to appear and the colours to identify each node by. In this case we uses the district colours. 

plt.legend(handles=handles, loc="upper left", frameon=True, title=" Sub-districts")
plt.title("Greater Accra Contacts")
plt.axis("off")
plt.tight_layout()
plt.show()



#How may contacts did each person have ? 
degrees= [d for _, d in G.degree()]       
#if one perosn had 4 contacts , their degree is 4

plt.figure(figsize=(12,6))
plt.hist(degrees, bins=range(0, max(degrees)+2), color="#B85042", edgecolor="white") 
plt.title("How may contacts did each person have ? ")
plt.xlabel("number of contacts")
plt.ylabel("number of people")

plt.tight_layout()
plt.show()



degree_df=pd.DataFrame(
    G.degree(),
    columns=["person_id","number_of_contacts"]
)

degree_df.head ()


plot_data =people.merge(
    degree_df, on="person_id"
)

plt.figure(figsize=(12,6))
plt.scatter(
    plot_data["number_of_contacts"],
    plot_data["secondary_cases"],
    alpha=0.6,
    color="#2C7873"
)

plt.title("Contacts vs people they infected")
plt.xlabel("number of contacts")
plt.ylabel("Secondary Cases ")

plt.tight_layout()
plt.show()




Skip to Main
SNA-3
Last Checkpoint: yesterday
Python [conda env:base] *
Not Trusted










Markdown

JupyterLab


Python [conda env:base] *


#How may contacts did each person have ? 
degrees= [d for _, d in G.degree()]       
#if one perosn had 4 contacts , their degree is 4

plt.figure(figsize=(12,6))
plt.hist(degrees, bins=range(0, max(degrees)+2), color="#B85042", edgecolor="white") 
plt.title("How may contacts did each person have ? ")
plt.xlabel("number of contacts")
plt.ylabel("number of people")

plt.tight_layout()
plt.show()


degree_df=pd.DataFrame(
    G.degree(),
    columns=["person_id","number_of_contacts"]
)

degree_df.head ()


plot_data =people.merge(
    degree_df, on="person_id"
)

plt.figure(figsize=(12,6))
plt.scatter(
    plot_data["number_of_contacts"],
    plot_data["secondary_cases"],
    alpha=0.6,
    color="#2C7873"
)

plt.title("Contacts vs people they infected")
plt.xlabel("number of contacts")
plt.ylabel("Secondary Cases ")

plt.tight_layout()
plt.show()









Part 2 — Turn network position into features
A machine learning model cannot read a picture of a network. We have to convert each person's position in the network into numbers. These are the same centrality measures from SNA 1, plus two new ones:

Feature	Plain meaning
degree	How many people did they contact?
betweenness	How often do they sit on the path between two other people? A bridge.
closeness	How quickly can they reach everybody else?
eigenvector	Are their contacts themselves well connected? Influence.
clustering	Do their contacts also know each other? A tight bubble scores high.
core_number	How deep inside the densest part of the network are they?
We then add the personal details we already have: age, household size, mask adherence and occupation.




deg_c   = nx.degree_centrality(G)
btw_c   = nx.betweenness_centrality(G,)
clo_c   = nx.closeness_centrality(G)
eig_c   = nx.eigenvector_centrality_numpy(G)
clus_c  = nx.clustering(G)
core_c  = nx.core_number(G)

features = pd.DataFrame({
    "person_id":   people["person_id"],
    "degree":      [deg_c[p]  for p in people["person_id"]],
    "betweenness": [btw_c[p]  for p in people["person_id"]],
    "closeness":   [clo_c[p]  for p in people["person_id"]],
    "eigenvector": [eig_c[p]  for p in people["person_id"]],
    "clustering":  [clus_c[p] for p in people["person_id"]],
    "core_number": [core_c[p] for p in people["person_id"]],
})

features = features.merge(
    people[["person_id", "age", "household_size", "mask_adherence",
            "occupation", "district", "secondary_cases"]],
    on="person_id")

features.head()



print("The 8 people with the highest betweenness - the bridges between districts:")
print()
top_bridges = features.nlargest(8, "betweenness")[
    ["person_id", "district", "occupation", "degree", "betweenness", "secondary_cases"]]
print(top_bridges.round(3).to_string(index=False))



num_cols = ["degree", "betweenness", "closeness", "eigenvector", "clustering",
            "core_number", "age", "household_size", "mask_adherence", "secondary_cases"]
corr = features[num_cols].corr()

fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(num_cols)))
ax.set_xticklabels(num_cols, rotation=45, ha="right")
ax.set_yticks(range(len(num_cols)))
ax.set_yticklabels(num_cols)
for i in range(len(num_cols)):
    for j in range(len(num_cols)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                fontsize=8, color="black" if abs(corr.iloc[i, j]) < 0.6 else "white")
plt.colorbar(im, label="correlation")
plt.title("How the features relate to each other")
plt.tight_layout()
plt.savefig("plots/03_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()

print()
print("Correlation with secondary_cases, strongest first:")
print(corr["secondary_cases"].drop("secondary_cases").sort_values(ascending=False).round(3))



Part 3 — REGRESSION: how many people will this person infect?
Classification (SNA 1) predicts a label — which group someone belongs to. Regression predicts a number.

Here the number is secondary_cases: how many other people this person went on to infect. If we can predict that from someone's position in the network, contact tracers can prioritise the people most likely to spread the disease before they do.

We judge a regression model with two scores:

R² — what share of the variation the model explains. 1.0 is perfect, 0 is useless.
RMSE — the typical size of the error, in the same units as the answer (people).



X=pd.get_dummies(
    features[[ "degree", "betweenness", "closeness", "eigenvector", "clustering",
            "core_number", "age", "household_size", "mask_adherence", "occupation"]],
    columns=["occupation"], drop_first=True)


y=features["secondary_cases"]

X_train, X_test, y_train, y_test=train_test_split(
    X, y, test_size=0.30, random_state=42)

print("Training on", len(X_train))
print("Testing on", len(X_test))
print(X.columns.tolist())
print(X.shape[1])



lin =make_pipeline(StandardScaler(), LinearRegression())
lin.fit(X_train, y_train)

pred_lin=lin.predict(X_test)

r2_lin=r2_score(y_test, pred_lin)
rmse_lin=np.sqrt(mean_squared_error(y_test, pred_lin))
mae=mean_absolute_error(y_test, pred_lin)


print("LINEAR REGRESSION")
print("R2:"       ,round(r2_lin,3))
print("RMSE:"     ,round(rmse_lin,2), "people")
print("MAE:"      ,round(mae,2), "people")


forest = RandomForestRegressor(n_estimators=400, random_state=42, min_samples_leaf=2)
forest.fit(X_train, y_train)

pred_ref =forest.predict(X_test)

r2_rf=r2_score(y_test, pred_ref)
rmse_rf=np.sqrt(mean_squared_error(y_test, pred_ref))
mae=mean_absolute_error(y_test, pred_ref)


print("RANDOM FOREST")
print("R2:"       ,round(r2_rf,3))
print("RMSE:"     ,round(rmse_rf,2), "people")
print("MAE:"      ,round(mae,2), "people")



# importance =(pd.Series(forest.feature_importances_, index=X.columns) .sort_values(ascending=False))


# print(importance)


X=pd.get_dummies(
    features[[ "core_number"]])


y=features["secondary_cases"]

X_train, X_test, y_train, y_test=train_test_split(
    X, y, test_size=0.30, random_state=42)

print("Training on", len(X_train))
print("Testing on", len(X_test))
print(X.columns.tolist())
print(X.shape[1])



forest = RandomForestRegressor(n_estimators=400, random_state=42, min_samples_leaf=2)
forest.fit(X_train, y_train)

pred_ref =forest.predict(X_test)

r2_rf=r2_score(y_test, pred_ref)
rmse_rf=np.sqrt(mean_squared_error(y_test, pred_ref))
mae=mean_absolute_error(y_test, pred_ref)


print("RANDOM FOREST")
print("R2:"       ,round(r2_rf,3))
print("RMSE:"     ,round(rmse_rf,2), "people")
print("MAE:"      ,round(mae,2), "people")



fig, ax=plt.subplots(1,2, figsize=(12,5), sharey=True)
lim = [-0.5, max(y_test.max(), pred_ref.max(),pred_lin.max())+1]

for a , pred, name, col in [(ax[0], pred_lin, "Liner Regression", "#E41515"),
                           (ax[1], pred_ref, "Randon FOrest", "#3000F0") ]:
    a.scatter(y_test, pred, alpha=0.7, color=col, edgecolors="white")
    a.plot(lim, lim, "k--",lw=1, label="prefect prediction")
    a.set_xlim(lim);a.set_ylim(lim)
    a.set_xlabel("actual cases")
    a.set_title(name)
    a.legend()
ax[0].set_ylabel   ("predicted Cases")
plt.tight_layout()
plt.show()



