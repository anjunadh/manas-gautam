from .config import *
def visualize_data(raw):
    sns.countplot(data=raw,x='source',hue='y'); plt.title('Before integrity screening (0 Normal, 1 COVID)'); plt.savefig(ROOT/'Figure_01_class_distribution.png',dpi=180); plt.close()
    examples=raw.groupby(['source','y'],group_keys=False).sample(n=1,random_state=SEED)
    fig,axes=plt.subplots(len(examples),3,figsize=(10,3*len(examples)),squeeze=False)
    for ax,(_,r) in zip(axes,examples.iterrows()):
        x=np.array(Image.open(r.image).convert('L').resize((SIZE,SIZE)))
        m=np.array(Image.open(r['mask']).convert('L').resize((SIZE,SIZE),Image.Resampling.NEAREST))>0
        for a,v,title in zip(ax,[x,m,x*m],[f'{r.source}: {r.y}','Reference lung mask','Reference ROI (visualization only)']):
            a.imshow(v,cmap='gray'); a.set_title(title); a.axis('off')
    plt.tight_layout(); fig.savefig(ROOT/'Figure_02_data_examples.png',dpi=180); plt.close(fig)

