#%%
from nilearn import datasets, plotting
import matplotlib.pyplot as plt
mni_template = datasets.load_mni152_template(resolution=1)

#%%
print(mni_template.shape)

data = mni_template.get_fdata()

for i in range(35, data.shape[2] - 50, 30):
    fig = plt.figure(frameon=False)  # No frame
    ax = plt.Axes(fig, [0., 0., 1., 1.])  # Full canvas
    ax.set_axis_off()
    fig.add_axes(ax)
    
    # Fix orientation: transpose + origin='lower'
    ax.imshow(data[:, :, i].T, cmap="cividis", origin="lower")
    
    fig.savefig(f"axial_slice_{i}.png", transparent=True, dpi=300)
    plt.close(fig)
