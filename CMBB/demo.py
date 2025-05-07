import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.svm import SVC
from sklearn.model_selection import KFold
from sklearn.metrics import confusion_matrix
from sklearn.manifold import TSNE
import os 

def procrustes(source, target):
    def fit(source, target):
        datas = (source, target)

        ##-------------- STEP 1: Normalize ---------------##
        ssqs = [np.sum(d**2, axis=0) for d in datas]
        norms = [ np.sqrt(np.sum(ssq)) for ssq in ssqs ]
        normed = [ data/norm for (data, norm) in zip(datas, norms) ]
        source, target = normed
        
        ##------ STEP 2: Calculate optimal rotation ------##
        U, s, Vh = np.linalg.svd(np.dot(target.T, source),
                                 full_matrices=False)
        T = np.dot(Vh.T, U.T)

        ##---------------- STEP 3: Scaling ---------------##
        ss = sum(s)
        scale = ss * norms[1] / norms[0]
        proj = scale * T
        
        return proj

    ##------------- STEP 4: Transformation -----------##
    proj = fit(source, target)
    return np.dot(source, proj)

def HyperAlign(data):

    ##----------- STEP 1: MAKE TEMPLATE -----------##
    # make preliminary template from subject 1 and adjust it
    template = np.copy(data[0])
    for x in range(1, len(data)):
        next = procrustes(data[x], template/(x+1))
        template += next
    template /= len(data)

    ##-------- STEP 2: NEW COMMON TEMPLATE --------##
    # align each subj to the template from STEP 1
    new_template = np.zeros(template.shape)
    for x in range(0, len(data)):
        next = procrustes(data[x], template)
        new_template += next
    new_template /= len(data)

    ##---- STEP 3: HYPER-ALIGN TO NEW TEMPLATE ----##
    # align each subj to the Final template from STEP 2
    aligned = [np.zeros(new_template.shape)] * len(data)
    for x in range(0, len(data)):
        next = procrustes(data[x], new_template)
        aligned[x] = next

    # data > Template > aligned data
    return aligned


# Generate Example 1 data using Random rotation matrix
Example1_data = []
for i in range(30): # 30 denotes the number of subjects
    tmp = []
    a = np.array([0, 1]) * np.abs(np.random.normal())
    theta = 0
    for j in range(4):
        theta = theta + np.pi/2 + 0.3*np.pi*np.random.normal()
        RM = np.array([[np.cos(theta), -np.sin(theta)],
                       [np.sin(theta),  np.cos(theta)]])

        b = np.dot(RM, a)
        tmp.append(b)
    Example1_data.append(np.array(tmp))
  
  
# Hyperalignment magic!
Example1_data_align = HyperAlign(Example1_data)



#%%


import matplotlib.pyplot as plt
import numpy as np
import os

color = ['#d11141', '#00b159', '#00aedb', '#f37735']  # colors for four conditions

# Create combined figure with 1 row and 6 columns
fig, axs = plt.subplots(1, 6, figsize=(20, 4), dpi=120)
fig.patch.set_facecolor('lightgray')

# Data limits
limmin1 = np.min(np.array(Example1_data)) * 1.2
limmax1 = np.max(np.array(Example1_data)) * 1.2
limmin2 = np.min(np.array(Example1_data_align)) * 1.2
limmax2 = np.max(np.array(Example1_data_align)) * 1.2

# --- Before Hyperalignment ---
for j in range(4):
    axs[0].arrow(0, 0, Example1_data[0][j, 0], Example1_data[0][j, 1], 
                 color=color[j], width=limmax1*0.005, head_width=limmax1*0.1, 
                 length_includes_head=True)
axs[0].set(xticks=[], yticks=[], xlim=(limmin1, limmax1), ylim=(limmin1, limmax1))
axs[0].set_facecolor('lightgray')

for j in range(4):
    axs[1].arrow(0, 0, Example1_data[1][j, 0], Example1_data[1][j, 1], 
                 color=color[j], width=limmax1*0.005, head_width=limmax1*0.1, 
                 length_includes_head=True)
axs[1].set(xticks=[], yticks=[], xlim=(limmin1, limmax1), ylim=(limmin1, limmax1))
axs[1].set_facecolor('lightgray')

for j in range(4):
    axs[2].scatter(np.array(Example1_data)[:, j, 0], np.array(Example1_data)[:, j, 1], 
                   s=20, c=color[j])
axs[2].set(xlabel='Voxel 1', ylabel='Voxel 2', 
           xticks=[], yticks=[], xlim=(limmin1, limmax1), ylim=(limmin1, limmax1))
axs[2].set_facecolor('lightgray')

# --- After Hyperalignment ---
for j in range(4):
    axs[3].arrow(0, 0, Example1_data_align[0][j, 0], Example1_data_align[0][j, 1], 
                 color=color[j], width=limmax2*0.005, head_width=limmax2*0.1, 
                 length_includes_head=True)
axs[3].set(xticks=[], yticks=[], xlim=(limmin2, limmax2), ylim=(limmin2, limmax2))
axs[3].set_facecolor('lightgray')

for j in range(4):
    axs[4].arrow(0, 0, Example1_data_align[1][j, 0], Example1_data_align[1][j, 1], 
                 color=color[j], width=limmax2*0.005, head_width=limmax2*0.1, 
                 length_includes_head=True)
axs[4].set(xticks=[], yticks=[], xlim=(limmin2, limmax2), ylim=(limmin2, limmax2))
axs[4].set_facecolor('lightgray')

for j in range(4):
    axs[5].scatter(np.array(Example1_data_align)[:, j, 0], np.array(Example1_data_align)[:, j, 1], 
                   s=20, c=color[j])
axs[5].set(xlabel='Voxel 1', ylabel='Voxel 2', 
           xticks=[], yticks=[], xlim=(limmin2, limmax2), ylim=(limmin2, limmax2))
axs[5].set_facecolor('lightgray')

# --- Titles and Annotations ---
fig.text(0.24, 0.92, 'Before Hyperalignment', ha='center', fontsize=20)
fig.text(0.76, 0.92, 'After Hyperalignment', ha='center', fontsize=20)

fig.text(0.09, 0.02, 'Subject 1', ha='center', fontsize=15)
fig.text(0.25, 0.02, 'Subject 2', ha='center', fontsize=15)
fig.text(0.42, 0.02, 'Data simulation for 30 subjects', ha='center', fontsize=15)

fig.text(0.59, 0.02, 'Subject 1', ha='center', fontsize=15)
fig.text(0.75, 0.02, 'Subject 2', ha='center', fontsize=15)
fig.text(0.92, 0.02, 'Data simulation for 30 subjects', ha='center', fontsize=15)

# # Save and show
# fig.tight_layout(rect=[0, 0.05, 1, 0.9])
# path = os.path.join(os.getcwd(), "demo_alignment.png")
# fig.savefig(path, transparent=True)
# plt.show()

