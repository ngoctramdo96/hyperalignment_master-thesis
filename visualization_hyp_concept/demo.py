#%%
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
# Plotting Example 1 data
color = ['#d11141', '#00b159', '#00aedb','#f37735'] # colors for four conditions
plt.figure(figsize=(8,4), dpi=120)
gs = gridspec.GridSpec(6, 7, height_ratios=[1,1,1,1,1,1],
                             width_ratios =[1,1,1,1,1,0.5,6], wspace=0.1, hspace=0.1)
count = 0
limmin = np.min(np.array(Example1_data))*1.2
limmax = np.max(np.array(Example1_data))*1.2
for i in range(6):
  for ii in range(5):
    plt.subplot(gs[i,ii])
    for j in range(4):
      plt.arrow(0,0,Example1_data[count][j,0],Example1_data[count][j,1], 
                color=color[j], width=limmax*0.005, head_width=limmax*0.1,
                length_includes_head=True)
    plt.xticks([])
    plt.yticks([])
    plt.xlim(limmin,limmax)
    plt.ylim(limmin,limmax)
    count += 1

plt.subplot(gs[:,6])
for j in range(4):
    plt.scatter(np.array(Example1_data)[:,j,0], 
                np.array(Example1_data)[:,j,1],
                s=10, c=color[j])
plt.xlabel('Voxel 1', fontname='Georgia', fontsize=12)
plt.ylabel('Voxel 2', fontname='Georgia', fontsize=12)
plt.xticks([])
plt.yticks([])
plt.xlim(limmin,limmax)
plt.ylim(limmin,limmax)
plt.suptitle('A. Before Hyperalignment: Individual subjects (left) | Group scatter (right)',
             fontsize=12,
             fontname='Georgia',
             y=0.95)

plt.savefig(os.path.join(r"C:\Users\Tram\OneDrive\Master's Thesis\images", 
                         'before_hyperalignment.png'),
            dpi=300,
            bbox_inches='tight',
            transparent=True)
plt.show()

#%%
# Plotting Example 1 data with Hyperalignment
color = ['#d11141', '#00b159', '#00aedb','#f37735'] # colors for four conditions
plt.figure(figsize=(8,4), dpi=120)
gs = gridspec.GridSpec(6, 7, height_ratios=[1,1,1,1,1,1],
                             width_ratios =[1,1,1,1,1,0.5,6], wspace=0.1, hspace=0.1)
count = 0
limmin = np.min(np.array(Example1_data_align))*1.2
limmax = np.max(np.array(Example1_data_align))*1.2
for i in range(6):
  for ii in range(5):
    plt.subplot(gs[i,ii])
    for j in range(4):
      plt.arrow(0,0,Example1_data_align[count][j,0],Example1_data_align[count][j,1], 
                color=color[j], width=limmax*0.005, head_width=limmax*0.1,
                length_includes_head=True)
    plt.xticks([])
    plt.yticks([])
    plt.xlim(limmin,limmax)
    plt.ylim(limmin,limmax)
    count += 1

plt.subplot(gs[:,6])
for j in range(4):
    plt.scatter(np.array(Example1_data_align)[:,j,0], 
                np.array(Example1_data_align)[:,j,1],
                s=10, c=color[j])
plt.xlabel('Voxel 1', fontname='Georgia', fontsize=12)
plt.ylabel('Voxel 2', fontname='Georgia', fontsize=12)
plt.xticks([])
plt.yticks([])
plt.xlim(limmin,limmax)
plt.ylim(limmin,limmax)
plt.suptitle('B. After Hyperalignment: Individual subjects (left) | Group scatter (right)',
             fontsize=12,
             fontname='Georgia',
             y=0.95)
plt.savefig(os.path.join(r"C:\Users\Tram\OneDrive\Master's Thesis\images", 
                         'after_hyperalignment.png'),
            dpi=300,
            bbox_inches='tight',
            transparent=True)
plt.show()

#%%