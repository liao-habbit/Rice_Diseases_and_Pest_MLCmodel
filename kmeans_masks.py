
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
from PIL import Image, ImageTk
from sklearn.cluster import KMeans
class KMeansMaskGUI:
    def __init__(self,root):
        self.root=root
        self.root.title("K-means Background Segmentation")
        self.root.geometry("1800x1000")
        self.input_folder=None
        self.output_folder=None
        self.image_paths=[]
        self.current_index=0
        self.image=None
        self.hsv=None
        self.labels=None
        self.cluster_masks=[]
        self.final_mask=None
        self.result=None
        self.sample_size=30000
        self.K=2
        self.background_cluster=None
        self.channel_vars={
            "H":tk.IntVar(master=self.root,value=1),
            "S":tk.IntVar(master=self.root,value=1),
            "V":tk.IntVar(master=self.root,value=0)
        }
        self.channel_indices={
            "H":0,
            "S":1,
            "V":2
        }
        self.selected_channels=[]
        self.selected_channel_indices=[]
        self.build_gui()
        self.root.bind_all("0",lambda event:self.select_cluster(0))
        self.root.bind_all("1",lambda event:self.select_cluster(1))
        self.root.bind_all("<Left>",lambda event:self.previous_image())
        self.root.bind_all("<Right>",lambda event:self.next_image())
        self.root.focus_set()
    def build_gui(self):
        top=tk.Frame(self.root)
        top.pack(fill="x",padx=10,pady=5)
        tk.Button(top,text="Select Input Folder",command=self.select_input_folder).pack(side="left",padx=5)
        tk.Button(top,text="Select Output Folder",command=self.select_output_folder).pack(side="left",padx=5)
        self.folder_label=tk.Label(top,text="No folder selected")
        self.folder_label.pack(side="left",padx=10)
        control=tk.Frame(self.root)
        control.pack(fill="x",padx=10,pady=5)
        tk.Label(control,text="Sample Size").pack(side="left")
        self.sample_slider=tk.Scale(control,from_=1000,to=100000,resolution=1000,orient="horizontal",length=400,command=self.update_sample_size)
        self.sample_slider.set(self.sample_size)
        self.sample_slider.pack(side="left",padx=10)
        self.sample_label=tk.Label(control,text=f"{self.sample_size:,}")
        self.sample_label.pack(side="left")
        tk.Button(control,text="Run K-means",command=self.run_kmeans).pack(side="left",padx=15)
        self.info_label=tk.Label(control,text="")
        self.info_label.pack(side="left",padx=10)
        channel_frame=tk.Frame(self.root)
        channel_frame.pack(fill="x",padx=10,pady=5)
        tk.Label(channel_frame,text="K-means HSV Channels:",font=("Arial",11,"bold")).pack(side="left",padx=5)
        for channel in ["H","S","V"]:
            tk.Checkbutton(channel_frame,text=channel,variable=self.channel_vars[channel],font=("Arial",11)).pack(side="left",padx=10)
        tk.Label(channel_frame,text="Select channels and click Run K-means").pack(side="left",padx=15)
        cluster_frame=tk.Frame(self.root)
        cluster_frame.pack(fill="x",padx=10,pady=5)
        tk.Label(cluster_frame,text="Keep Cluster:").pack(side="left",padx=5)
        self.cluster0_button=tk.Button(cluster_frame,text="0",width=15,command=lambda:self.select_cluster(0))
        self.cluster0_button.pack(side="left",padx=5)
        self.cluster1_button=tk.Button(cluster_frame,text="1",width=15,command=lambda:self.select_cluster(1))
        self.cluster1_button.pack(side="left",padx=5)
        self.background_label=tk.Label(cluster_frame,text="Keep: None")
        self.background_label.pack(side="left",padx=15)
        navigation=tk.Frame(self.root)
        navigation.pack(fill="x",padx=10,pady=5)
        tk.Button(navigation,text="Previous",width=12,command=self.previous_image).pack(side="left",padx=5)
        tk.Button(navigation,text="Next",width=12,command=self.next_image).pack(side="left",padx=5)
        self.progress_label=tk.Label(navigation,text="")
        self.progress_label.pack(side="left",padx=20)
        self.display_frame=tk.Frame(self.root)
        self.display_frame.pack(fill="both",expand=True,padx=10,pady=10)
        self.display_labels=[]
    def select_input_folder(self):
        folder=filedialog.askdirectory()
        if not folder:
            return
        self.input_folder=Path(folder)
        extensions={".jpg",".jpeg",".png",".bmp",".tif",".tiff"}
        self.image_paths=sorted([p for p in self.input_folder.rglob("*") if p.suffix.lower() in extensions])
        self.current_index=0
        self.folder_label.config(text=f"{len(self.image_paths)} images")
        if self.image_paths:
            self.load_image()
    def select_output_folder(self):
        folder=filedialog.askdirectory()
        if not folder:
            return
        self.output_folder=Path(folder)
        (self.output_folder/"images").mkdir(parents=True,exist_ok=True)
        print(f"Output folder: {self.output_folder}")
    def update_sample_size(self,value):
        self.sample_size=int(float(value))
        self.sample_label.config(text=f"{self.sample_size:,}")
    def load_image(self):
        if not self.image_paths:
            return
        path=self.image_paths[self.current_index]
        self.image=cv2.imread(str(path))
        if self.image is None:
            print(f"Cannot read image: {path}")
            return
        self.hsv=cv2.cvtColor(self.image,cv2.COLOR_BGR2HSV)
        self.labels=None
        self.cluster_masks=[]
        self.final_mask=None
        self.result=None
        self.background_cluster=None
        self.background_label.config(text="Keep: None")
        self.cluster0_button.config(relief="raised")
        self.cluster1_button.config(relief="raised")
        self.progress_label.config(text=f"{self.current_index+1} / {len(self.image_paths)}")
        self.run_kmeans()
    def run_kmeans(self):
        if self.image is None:
            return
        self.selected_channels=[channel for channel,variable in self.channel_vars.items() if variable.get()==1]
        if not self.selected_channels:
            messagebox.showwarning("No Channel Selected","Please select at least one HSV channel.")
            return
        self.selected_channel_indices=[self.channel_indices[channel] for channel in self.selected_channels]
        self.background_cluster=None
        self.final_mask=None
        self.result=None
        self.background_label.config(text="Keep: None")
        self.cluster0_button.config(relief="raised")
        self.cluster1_button.config(relief="raised")
        h,w=self.image.shape[:2]
        pixels=self.hsv[:,:,self.selected_channel_indices]
        pixels=pixels.reshape(-1,len(self.selected_channels)).astype(np.float32)
        sample_size=min(self.sample_size,len(pixels))
        rng=np.random.default_rng(42)
        sample_index=rng.choice(len(pixels),sample_size,replace=False)
        sample=pixels[sample_index]
        kmeans=KMeans(n_clusters=self.K,n_init=10,random_state=42)
        kmeans.fit(sample)
        labels=kmeans.predict(pixels)
        self.labels=labels.reshape(h,w)
        self.cluster_masks=[]
        for cluster_id in range(self.K):
            mask=(self.labels==cluster_id).astype(np.uint8)*255
            cluster_image=cv2.bitwise_and(self.image,self.image,mask=mask)
            self.cluster_masks.append(cluster_image)
        self.show_all()
        self.show_cluster_information()
    def show_cluster_information(self):
        information=[]
        for cluster_id in range(self.K):
            mask=self.labels==cluster_id
            pixels=self.hsv[mask]
            if len(pixels)==0:
                continue
            channel_info=[]
            for channel,channel_index in zip(self.selected_channels,self.selected_channel_indices):
                values=pixels[:,channel_index]
                mean=np.mean(values)
                channel_info.append(f"{channel} Mean={mean:.1f}")
            ratio=len(pixels)/self.labels.size
            information.append(f"Cluster {cluster_id}: "+", ".join(channel_info)+f", Area={ratio*100:.1f}%")
        self.info_label.config(text=" | ".join(information))
    def select_cluster(self,cluster_id):
        if self.labels is None:
            return
        self.background_cluster=1-cluster_id
        self.background_label.config(text=f"Keep: Cluster {cluster_id}")
        self.cluster0_button.config(relief="sunken" if cluster_id==0 else "raised")
        self.cluster1_button.config(relief="sunken" if cluster_id==1 else "raised")
        self.apply_mask()
        self.save_and_next()
    def apply_mask(self):
        if self.labels is None or self.background_cluster is None:
            return
        background_mask=(self.labels==self.background_cluster).astype(np.uint8)*255
        kernel=np.ones((5,5),np.uint8)
        background_mask=cv2.morphologyEx(background_mask,cv2.MORPH_OPEN,kernel)
        background_mask=cv2.morphologyEx(background_mask,cv2.MORPH_CLOSE,kernel)
        self.final_mask=cv2.bitwise_not(background_mask)
        self.result=cv2.bitwise_and(self.image,self.image,mask=self.final_mask)
        self.show_all()
    def save_and_next(self):
        if self.output_folder is None:
            print("Please select output folder.")
            return
        if self.result is None:
            print("Masked image is not available.")
            return
        relative_path=self.image_paths[self.current_index].relative_to(self.input_folder)
        output_image_path=self.output_folder/"images"/relative_path
        output_image_path.parent.mkdir(parents=True,exist_ok=True)
        success=cv2.imwrite(str(output_image_path),self.result)
        if not success:
            print(f"Save failed: {output_image_path}")
            return
        print(f"Saved: {output_image_path}")
        if self.current_index<len(self.image_paths)-1:
            self.current_index+=1
            self.load_image()
        else:
            print("All images processed.")
    def show_all(self):
        for widget in self.display_frame.winfo_children():
            widget.destroy()
        images=[("Original",self.image)]
        if len(self.cluster_masks)==self.K:
            for cluster_id,cluster_image in enumerate(self.cluster_masks):
                images.append((f"Cluster {cluster_id}",cluster_image))
        if self.result is not None:
            images.append(("Masked Image",self.result))
        self.display_labels=[]
        for index,(title,image) in enumerate(images):
            frame=tk.Frame(self.display_frame,relief="groove",borderwidth=2)
            frame.grid(row=0,column=index,padx=10,pady=10,sticky="n")
            tk.Label(frame,text=title,font=("Arial",14)).pack()
            display=self.prepare_display_image(image)
            label=tk.Label(frame,image=display)
            label.image=display
            label.pack()
            self.display_labels.append(label)
    def prepare_display_image(self,image):
        if len(image.shape)==2:
            image=cv2.cvtColor(image,cv2.COLOR_GRAY2RGB)
        else:
            image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        h,w=image.shape[:2]
        max_width=300
        max_height=650
        scale=min(max_width/w,max_height/h,1)
        new_w=max(1,int(w*scale))
        new_h=max(1,int(h*scale))
        image=cv2.resize(image,(new_w,new_h),interpolation=cv2.INTER_AREA)
        return ImageTk.PhotoImage(Image.fromarray(image))
    def next_image(self):
        if not self.image_paths:
            return
        if self.current_index<len(self.image_paths)-1:
            self.current_index+=1
            self.load_image()
    def previous_image(self):
        if not self.image_paths:
            return
        if self.current_index>0:
            self.current_index-=1
            self.load_image()

            
if __name__=="__main__":
    root=tk.Tk()
    app=KMeansMaskGUI(root)
    root.mainloop()
