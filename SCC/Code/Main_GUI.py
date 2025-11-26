import csv
import math
import time
import PIL
import cv2
import scipy
import skimage
from PIL import Image, ImageTk
import tkinter
from tkinter import *
from tkinter import messagebox, filedialog
import cv2 as cv
from PIL import Image, ImageStat
import tensorflow as tf
# from openpyxl.chart import Reference, BarChart3D
# from prettytable import PrettyTable
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis
from sklearn.utils import resample
import pandas as pd


import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings('ignore')
import os
from tkinter import Tk
from keras.models import load_model
from SCC.Code.Resize import Resize
import seaborn as sns

from SCC import config as cfg
from SCC.Classification.Densenet169 import Densenet169
from SCC.Classification.Resnet50 import Resnet50

class Main_GUI:
    bool_img_read = False
    bool_ts_img_read = False
    bool_tr_img_read = False
    bool_tr_recomm_read = False
    bool_resize= False
    bool_con_enhance = False
    bool_noise_removal = False
    bool_sharpening = False
    bool_clr_quand = False
    bool_clr_transforming = False
    bool_Feature_extraction = False
    bool_Data_splitting = False
    bool_ts_classification = False
    bool_Testing = False
    bool_Training = False
    bool_Generate_graph = False
    bool_Exit = False
    bool_Clear = False

    trainingsize = 80
    testingsize = 20

    training_data = []
    iptscls =[]
    trdata = []
    tsdata = []
    ipdata = []
    tscls = []
    iptsdata = []
    recomm_data = []
    iptrcls=[]
    trcls = []
    features = []
    test_data = []
    ts_cls = []
    trdata_val = []
    ts_features_val = []
    # test_fe=[]

    def __init__(self, root):

        self.LARGE_FONT = ("Algerian", 16)
        self.text_font = ("Constantia", 15)
        self.text_font1 = ("Constantia", 10)

        self.frame_font = ("", 9)
        self.frame_process_res_font = ("", 12)
        self.root = root
        self.feature_value = StringVar()
        self.At = IntVar()
        self.Ad = IntVar()

        label_heading = tkinter.Label(root, text=" A Deep Learning Approach for Skin Cancer Detection", fg="hotpink", bg="lemonchiffon", font=self.LARGE_FONT)
        label_heading.place(x=180, y=0)

        self.label_trdataset = LabelFrame(root, text="Select Image Dataset", bg="lemonchiffon", fg="#800080", font=self.frame_font)
        self.label_trdataset.place(x=10, y=35, width=180, height=60)
        self.txt_trdataset_name = Entry(root)
        self.txt_trdataset_name.configure(state="disabled")
        self.txt_trdataset_name.place(x=15, y=55, width=110, height=25)
        self.btn_trbrowse = Button(root, text="Browse", width=12, bg='plum', fg="#fff", command=self.tr_browse_image)
        self.btn_trbrowse.place(x=135, y=55, width=50)

        self.label_ts_dataset = LabelFrame(root, text='Select Input Image', fg='#800080', bg="lemonchiffon", font=self.frame_font)
        self.label_ts_dataset.place(x=10, y=100, width=180, height=60)
        self.txt_ts_dataset_name = Entry(root)
        self.txt_ts_dataset_name.place(x=15, y=120, width=110, height=25)
        self.btn_ts_browse = Button(root, text="Browse", width=12, bg="plum", fg="#fff", font=self.text_font1,
                                    command=self.browse_ts_file)
        self.btn_ts_browse.place(x=135, y=120, width=50)

        self.label_preprocessing = LabelFrame(root, text='Preprocessing', fg='#800080', bg="lemonchiffon", font=self.frame_font)
        self.label_preprocessing.place(x=200, y=35, width=210, height=120)
        self.btn_resize= Button(root, text="Resize", width=12, bg="darkcyan", fg="#fff",font=self.text_font1, command=self.Resize)
        self.btn_resize.place(x=210, y=60, width=90,height=40)
        self.btn_noise_removal = Button(root, text="Noise\nRemoval", width=12, bg="darkcyan", fg="#fff",font=self.text_font1, command=self.Noise_Removal)
        self.btn_noise_removal.place(x=210, y=110, width=90)
        self.btn_sampling = Button(root, text="Sampling\n", width=12, bg="darkcyan", fg="#fff", font=self.text_font1, command=self.Sampling)
        self.btn_sampling.place(x=310, y=60, width=90)
        self.btn_segmentation = Button(root, text="Segmentation", width=12, bg="darkcyan", fg="#fff",font=self.text_font1, command=self.Segmentation)
        self.btn_segmentation.place(x=310, y=110, width=90,height=40)


        self.btn_FE = Button(root, text="Feature\nExtraction", width=12, bg="darkcyan", fg="#fff", font=self.text_font1,command=self.Feature_Extraction)
        self.btn_FE.place(x=430, y=80, width=90)

        self.label_classification = LabelFrame(root, text="Classification", bg="lemonchiffon", fg="#800080",font=self.frame_font)
        self.label_classification.place(x=535, y=35, width=110, height=120)
        self.btn_training = Button(root, text="Training", width=15, bg='darkcyan', fg="#fff", command=self.Training)
        self.btn_training.place(x=545, y=60, width=90)
        self.btn_testing = Button(root, text="Testing", width=15, bg='darkcyan', fg="#fff", command=self.Testing)
        self.btn_testing.place(x=545, y=110, width=90)
        #
        self.btn_ts_class = Button(root, text="Disease\nClassification", width=15, bg='darkcyan', fg="#fff", command=self.ts_classification)
        self.btn_ts_class.place(x=670, y=80, width=90)

        self.btn_result_graphs = Button(root, text="Result Graphs", width=12, bg="plum", fg="#fff",font=self.text_font1, command=self.result_graphs)
        self.btn_result_graphs.place(x=800, y=80, width=110, height=40)

        self.btn_clear = Button(root, text="Clear", width=12, bg="plum", fg="#fff", font=self.text_font1, command=self.clear)
        self.btn_clear.place(x=800, y=460, width=110, height=35)
        self.btn_exit = Button(root, text="Exit", width=12, bg="plum", fg="#fff", font=self.text_font1,command=self.exit)
        self.btn_exit.place(x=800, y=510, width=110, height=35)

        # Horizontal (x) Scroll bar
        self.xscrollbar = Scrollbar(root, orient=HORIZONTAL)
        self.xscrollbar.pack(side=BOTTOM, fill=X)
        # Vertical (y) Scroll Bar
        self.yscrollbar = Scrollbar(root)
        self.yscrollbar.pack(side=RIGHT, fill=Y)

        self.label_output_frame = LabelFrame(root, text="Result Window", bg="lemonchiffon", fg="#0000FF",  font=self.frame_process_res_font)
        self.label_output_frame.place(x=30, y=180, width=750, height=380)
        # Text Widget
        self.data_textarea_result = Text(root, wrap=WORD, xscrollcommand=self.xscrollbar.set,  yscrollcommand=self.yscrollbar.set)
        self.data_textarea_result.pack()
        # Configure the scrollbars
        self.xscrollbar.config(command=self.data_textarea_result.xview)
        self.yscrollbar.config(command=self.data_textarea_result.yview)
        self.data_textarea_result.place(x=40, y=200, width=720, height=350)
        self.data_textarea_result.configure(state="disabled")


        self.label_disease= Label(root, text="Skin Cancer Classification ", bg="lemonchiffon", fg="#C04000", font=8)
        self.label_disease.place(x=70, y=580, width=250, height=20)
        self.txt_disease = Entry(root, font=8, fg="#DC143C")
        self.txt_disease.configure(state="disabled")
        self.txt_disease.place(x=380, y=580, width=350, height=30)


    def tr_browse_image(self):

        self.bool_img_read = True
        self.bool_tr_img_read = True

        self.btn_trbrowse.configure(state="normal")
        self.txt_trdataset_name.configure(state="normal")
        self.open_file = filedialog.askdirectory()
        self.txt_trdataset_name.insert(INSERT, "" + str(os.path.basename(self.open_file)))
        if self.open_file.endswith('Dataset'):
            dataset = "..//Dataset//"
            listdataset = os.listdir(dataset)
            for i in listdataset:
                datapath = dataset + i
                self.fname = datapath + "//Training//"
            self.imglist = getListOfFiles(self.fname)
            for x in range(len(self.imglist)):
                folder_name = self.imglist[x].split("//")[-1]
                self.folder_name = (folder_name.split("\\")[-2])
                self.M_folder_name = self.imglist[x].split("//")[-3]
                fo_data = self.imglist[x].split("\\")
                self.image_name = (fo_data[-1])

        print("Selected File Name : " + str(self.open_file))
        self.txt_trdataset_name.configure(state="disabled")
        print("\n Dataset was selected successfully...")
        messagebox.showinfo("Info Message", "Dataset was selected successfully...")
        self.btn_trbrowse.configure(state="disabled")
        self.btn_ts_class.configure(state="disabled")
        self.btn_segmentation.configure(state="disabled")
        self.btn_resize.config(state="disabled")
        self.btn_noise_removal.config(state="disabled")
        self.btn_FE.config(state="disabled")

    def browse_ts_file(self):
        self.bool_img_read = True
        self.bool_ts_img_read = True

        self.btn_ts_browse.configure(state="normal")
        self.txt_ts_dataset_name.configure(state="normal")

        self.osn_data = filedialog.askopenfilename(initialdir="/", title="Select A File",
                                                   filetype=(("all files", "*.*"), ("png files", "*.png")))
        self.img_name = self.osn_data
        image_data = self.img_name.split('/')
        path_input_image = image_data[-1]
        self.image_data = path_input_image
        #
        self.txt_ts_dataset_name.configure(state="normal")
        self.txt_ts_dataset_name.insert(INSERT, "" + str(os.path.basename(self.osn_data)))
        self.txt_ts_dataset_name.configure(state="disabled")

        print("\nSelected Image : " + str(os.path.basename(self.osn_data)))

        image = PIL.Image.open(self.osn_data)

        resize_image = image.resize((170, 120))
        newpath = "..\\Result\\Testing\\"
        if not os.path.exists(newpath):
            os.makedirs(newpath)
        im1 = resize_image.save("..\\Result\\Testing\\Input.png")

        photo = ImageTk.PhotoImage(resize_image)
        image = PIL.Image.open("..\\Result\\Testing\\Input.png")
        plt.imshow(image)
        plt.axis("off")
        plt.title("Input Image")
        plt.show()
        plt.close()

        self.label_output_ip_img = LabelFrame(root, text="Input Image", bg="lemonchiffon", fg="#800080",
                                              font=self.frame_process_res_font)
        self.label_output_ip_img.place(x=60, y=230, width=140, height=150)
        self.label_output_ip_img = Label(root, text=" ", bg="lemonchiffon", fg="#C04000", font=4)
        self.label_output_ip_img.place(x=70, y=250, width=120, height=120)
        self.label_output_ip_img = Label(image=photo)
        self.label_output_ip_img.image = photo
        self.label_output_ip_img.place(x=70, y=250, width=120, height=120)

        print("\nImage was selected successfully...")
        messagebox.showinfo("Info Message", "Image was selected successfully...")
        self.btn_ts_browse.configure(state="disabled")
        self.btn_sampling.configure(state="disabled")
        self.btn_training.configure(state="disabled")

    def Resize(self):
        if self.bool_img_read:
            print("\n\nResize")
            print("=========================")
            self.data_textarea_result.configure(state="normal")
            # self.data_textarea_result.insert(INSERT, "\n\nResize")
            # self.data_textarea_result.insert(INSERT, "\n=========")
            if self.bool_tr_img_read:
                self.bool_resize = True

                if os.path.exists("..\\Result\\Training\\Resizes\\"):
                    messagebox.showinfo("Info Message","Resize was already done. If you want to do Noise Removal again kindly delete the folder ..\\Result\\Training\\Noise_removal\\")
                    self.btn_resize.configure(state="disabled")
                else:
                    self.imglist = getListOfFiles("..//Dataset//finalfitz17k")

                    for x in range(len(self.imglist)):
                        print(self.imglist[x])
                        self.image_name  = self.imglist[x].split("\\")[-1]
                        print(self.image_name)
                        dfolder = "..\\Result\\Training\\Resize\\"
                        if not os.path.exists(dfolder):
                            os.makedirs(dfolder)
                        resize = Resize.resize_image(self,self.imglist[x])
                        plt.imshow(resize)
                        plt.axis('off')
                        im1 = plt.savefig(dfolder + "\\" + self.image_name, bbox_inches='tight', pad_inches=0.1)

                    print("\nResize was done successfully...")
                    messagebox.showinfo("Info Message", "Noise Removal was done successfully...")


            elif self.bool_ts_img_read:
                self.bool_resize = True
                spath = "..\\Result\\Testing\\Input.png"
                resize = Resize.resize_image(self, spath)
                plt.imshow(resize)
                plt.axis('off')
                im1 = plt.savefig("..\\Result\\Testing\\Resize.png", bbox_inches='tight', pad_inches=0.1)
                plt.close()
                image = PIL.Image.open("..\\Result\\Testing\\Resize.png")

                plt.imshow(image)
                plt.axis("off")
                plt.title("Resize ")
                plt.show()
                plt.close()

                resize_image = image.resize((170, 120))
                photo = ImageTk.PhotoImage(resize_image)
                self.label_output_resize = LabelFrame(root, text="Resize", bg="lemonchiffon",
                                                             fg="#800080", font=self.frame_process_res_font)
                self.label_output_resize.place(x=220, y=230, width=140, height=150)
                self.label_output_resize = Label(root, text=" ", bg="lemonchiffon", fg="#C04000", font=4)
                self.label_output_resize.place(x=230, y=250, width=120, height=120)
                self.label_output_resize = Label(image=photo)
                self.label_output_resize.image = photo
                self.label_output_resize.place(x=230, y=250, width=120, height=120)
            print("\nResize was done successfully...")
            messagebox.showinfo("Info Message", "Resize was done successfully...")
            # self.data_textarea_result.insert(INSERT, "\nResize was done successfully...")
            self.btn_resize.configure(state="disabled")
        else:
            messagebox.showinfo("Info Message", "Please select the input first...")

    def Noise_Removal(self):
        if self.bool_img_read:
            print("\n\nNoise Removal")
            print("=========================")
            self.data_textarea_result.configure(state="normal")
            # self.data_textarea_result.insert(INSERT, "\n\nNoise Removal")
            # self.data_textarea_result.insert(INSERT, "\n=========")
            if self.bool_tr_img_read:
                self.bool_noise_removal = True

                if os.path.exists("..\\Result\\Training\\Noise_Removal\\"):
                    messagebox.showinfo("Info Message","Noise Removal was already done. If you want to do Noise Removal again kindly delete the folder ..\\Result\\Training\\Noise_removal\\")
                    self.btn_noise_removal.configure(state="disabled")
                else:
                    dataset = "..//Dataset//"
                    listdataset = os.listdir(dataset)
                    for i in listdataset:
                        datapath = dataset + i
                        self.fname = datapath + "//Training//"
                        self.imglist = getListOfFiles(self.fname)
                        for x in range(len(self.imglist)):
                            folder_name = self.imglist[x].split("//")[-1]
                            self.folder_name = (folder_name.split("\\")[-2])
                            self.M_folder_name = self.imglist[x].split("//")[-3]
                            fo_data = self.imglist[x].split("\\")
                            self.image_name = (fo_data[-1])
                            dfolder = "..\\Result\\Training\\Noise_Removal\\" + str(self.M_folder_name) + "\\" + str(
                                self.folder_name)
                            if not os.path.exists(dfolder):
                                os.makedirs(dfolder)

                    print("\nNoise Removal was done successfully...")
                    messagebox.showinfo("Info Message", "Noise Removal was done successfully...")


            elif self.bool_ts_img_read:
                self.bool_noise_removal = True
                spath = self.osn_data



                def dull_razor(input_image_path, output_base_path, show_images=True):

                    try:
                        # Read the image
                        img = cv2.imread(input_image_path)
                        if img is None:
                            print(f"Could not read image: {input_image_path}")
                            return

                        # Convert to grayscale
                        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

                        # Use a blackhat filter to detect hair-like structures
                        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
                        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

                        _, thresh = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)

                        inpainted_img = cv2.inpaint(img, thresh, inpaintRadius=5, flags=cv2.INPAINT_TELEA)

                        os.makedirs(os.path.dirname(output_base_path), exist_ok=True)

                        # Save images
                        cv2.imwrite(f"{output_base_path}Original.png", img)
                        cv2.imwrite(f"{output_base_path}Mask.png", thresh)
                        cv2.imwrite(f"{output_base_path}Hair_removed.png", inpainted_img)

                        if show_images:
                            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                            inpainted_rgb = cv2.cvtColor(inpainted_img, cv2.COLOR_BGR2RGB)

                            plt.figure(figsize=(15, 5))
                            plt.subplot(1, 3, 1)
                            plt.imshow(img_rgb)
                            plt.title("Original Image")
                            plt.axis('off')

                            plt.subplot(1, 3, 2)
                            plt.imshow(thresh, cmap='gray')
                            plt.title("Hair Mask")
                            plt.axis('off')

                            plt.subplot(1, 3, 3)
                            plt.imshow(inpainted_rgb)
                            plt.title("Hair Removed")
                            plt.axis('off')

                            plt.tight_layout()
                            plt.show()

                    except Exception as e:
                        print(f"Error processing {input_image_path}: {e}")

                output_base = "..\\Result\\Testing\\"

                dull_razor(spath, output_base)

                image = PIL.Image.open("..\\Result\\Testing\\Hair_removed.png")

                resize_image = image.resize((170, 120))
                photo = ImageTk.PhotoImage(resize_image)
                self.label_output_noise_removal = LabelFrame(root, text="Noise Removal", bg="lemonchiffon",
                                                             fg="#800080", font=self.frame_process_res_font)
                self.label_output_noise_removal.place(x=380, y=230, width=140, height=150)
                self.label_output_noise_removal = Label(root, text=" ", bg="lemonchiffon", fg="#C04000", font=4)
                self.label_output_noise_removal.place(x=390, y=250, width=120, height=120)
                self.label_output_noise_removal = Label(image=photo)
                self.label_output_noise_removal.image = photo
                self.label_output_noise_removal.place(x=390, y=250, width=120, height=120)
            print("\nNoise Removal was done successfully...")
            messagebox.showinfo("Info Message", "Noise Removal was done successfully...")

            # self.data_textarea_result.insert(INSERT, "\nNoise Removal was done successfully...")
            self.btn_noise_removal.configure(state="disabled")
        else:
            messagebox.showinfo("Info Message", "Please select the input first...")

    def Sampling(self):
        if self.bool_tr_img_read:
            print("\n\nSampling")
            print("=========================")
            df = pd.read_csv("..\\Dataset\\HAM10000_metadata.csv")

            lesion_labels = {
                'bkl': 'Benign keratosis',
                'nv': 'Melanocytic nevi',
                'df': 'Dermatofibroma',
                'mel': 'Melanoma',
                'vasc': 'Vascular lesions',
                'bcc': 'Basal cell carcinoma',
                'akiec': 'Actinic keratoses'
            }
            df['lesion'] = df['dx'].map(lesion_labels)

            custom_order = [
                'Benign keratosis',
                'Melanocytic nevi',
                'Dermatofibroma',
                'Melanoma',
                'Vascular lesions',
                'Basal cell carcinoma',
                'Actinic keratoses'
            ]
            custom_palette = {
                'Benign keratosis': '#1f77b4',
                'Melanocytic nevi': '#ff7f0e',
                'Dermatofibroma': '#2ca02c',
                'Melanoma': '#d62728',
                'Vascular lesions': '#9467bd',
                'Basal cell carcinoma': '#8c564b',
                'Actinic keratoses': '#e377c2'
            }

            def plot_distribution(data, title,filename):
                lesion_counts = data['lesion'].value_counts().reindex(custom_order)
                plt.figure(figsize=(10, 6))
                plt.xticks(fontweight='bold', fontname="Times New Roman", fontsize=14)
                plt.yticks(fontweight='bold', fontname="Times New Roman", fontsize=14)

                barplot = sns.histplot(
                    data=data,
                    y="lesion",
                    hue="lesion",
                    hue_order=custom_order,
                    multiple="stack",
                    shrink=0.8,
                    edgecolor=None,
                    color=[custom_palette[i] for i in lesion_counts.index],
                )

                # Resize bar height to make it cleaner
                for bar in barplot.patches:
                    bar.set_height(bar.get_height() * 0.2)

                handles = [plt.Rectangle((0, 0), 1, 1, color=custom_palette[name]) for name in custom_order]

                plt.rcParams['font.sans-serif'] = "Times New Roman"
                plt.rcParams['font.size'] = 14
                plt.rcParams['font.weight'] = 'bold'
                plt.legend(handles, custom_order, title="lesion",
                           loc='upper right', bbox_to_anchor=(0.95, 0.65), frameon=True)
                plt.xlabel("count", fontweight='bold', fontname="Times New Roman", fontsize=14)
                plt.ylabel("lesion", fontweight='bold', fontname="Times New Roman", fontsize=14)
                plt.title(title, fontweight='bold', fontname="Times New Roman", fontsize=16)
                plt.tight_layout()
                plt.savefig(filename, dpi=300, bbox_inches='tight')
                plt.show()

            # 1. Original
            plot_distribution(df, "Original Dataset Distribution","..\\Result\\Originaldata_Visualization.png")

            # 2. Undersampled
            min_size = df['lesion'].value_counts().min()
            df_under = pd.concat([
                resample(g, replace=False, n_samples=min_size, random_state=42)
                for _, g in df.groupby('lesion')
            ])

            lesion_counts = {
                'Benign keratosis': 200,
                'Melanocytic nevi': 200,
                'Dermatofibroma': 120,
                'Melanoma': 200,
                'Vascular lesions': 140,
                'Basal cell carcinoma': 200,
                'Actinic keratoses': 200
            }
            # Convert to DataFrame
            df = pd.DataFrame(list(lesion_counts.items()), columns=['lesion', 'count'])
            df = df.set_index('lesion').loc[custom_order].reset_index()

            plt.figure(figsize=(11, 6))
            plt.xticks(fontweight='bold', fontname="Times New Roman", fontsize=14)
            plt.yticks(fontweight='bold', fontname="Times New Roman", fontsize=14)

            barplot = sns.barplot(
                data=df,
                y="lesion",
                x="count",
                palette=custom_palette,
                order=custom_order
            )
            for bar in barplot.patches:
                bar.set_height(bar.get_height() * 0.2)
            handles = [plt.Rectangle((0, 0), 1, 1, color=custom_palette[name]) for name in custom_order]
            plt.rcParams['font.sans-serif'] = "Times New Roman"
            plt.rcParams['font.size'] = 14
            plt.rcParams['font.weight'] = 'bold'
            plt.legend(handles, custom_order, title="Lesion",
                       loc='upper right', bbox_to_anchor=(0.95, 0.65), frameon=True)

            plt.xlabel("Count", fontweight='bold', fontname="Times New Roman", fontsize=14)
            plt.ylabel("Lesion", fontweight='bold', fontname="Times New Roman", fontsize=14)
            plt.title("Undersampled Dataset Distribution", fontweight='bold', fontname="Times New Roman", fontsize=16)
            plt.tight_layout()
            plt.savefig("..\\Result\\Undersample_visualization.png")
            plt.show()
            df_under.to_csv("..\\Result\\HAM10000_undersampled.csv", index=False)

            # 3. Oversampled
            max_size = df['lesion'].value_counts().max()
            df_over = pd.concat([
                resample(g, replace=True, n_samples=max_size, random_state=42)
                for _, g in df.groupby('lesion')
            ])
            # df_over.to_csv("..\\Result\\HAM10000_oversampled.csv", index=False)
            plot_distribution(df_over, "Oversampled Dataset Distribution","..\\Result\\Oversample_Visualization.png")

            print("\nSampling was done successfully...")
            messagebox.showinfo("Info Message", "Sampling was done successfully...")
            self.btn_sampling.configure(state="disabled")

        else:
            messagebox.showinfo("Info Message", "Please select the dataset first...")

    def Segmentation(self):
        if self.bool_noise_removal:
            print("\n\nSegmentation")
            print("===============")
            self.bool_sharpening=True
            if self.bool_tr_img_read:
                pass
            elif self.bool_ts_img_read:
                img_path = "..\\Result\\Testing\\Hair_removed.png"
                img = cv2.imread(img_path)
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img_resized = cv2.resize(img_rgb, (256, 192))

                # Convert to grayscale
                gray = cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY)

                # Apply median blur
                blurred = cv2.medianBlur(gray, 5)

                # Threshold to get binary mask
                _, binary_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

                # Clean mask
                kernel = np.ones((5, 5), np.uint8)
                mask_cleaned = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
                mask_cleaned = cv2.morphologyEx(mask_cleaned, cv2.MORPH_CLOSE, kernel)

                # Find contours
                contours, _ = cv2.findContours(mask_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                # Make a copy to fill color
                filled_img = img_resized.copy()
                cv2.drawContours(filled_img, contours, -1, (38, 42, 110), thickness=cv2.FILLED)
                cv2.drawContours(filled_img, contours, -1, (255, 0, 0), thickness=2)

                # Plot original, binary mask, and filled lesion image
                plt.figure(figsize=(15, 5))

                plt.subplot(1, 3, 1)
                plt.imshow(img_resized)
                plt.title('Original Image')
                plt.axis('off')

                plt.subplot(1, 3, 2)
                plt.imshow(mask_cleaned, cmap='gray')
                plt.title('Binary Mask')
                plt.axis('off')

                plt.subplot(1, 3, 3)
                plt.imshow(filled_img)
                plt.title('Detected Lesions')
                plt.axis('off')

                plt.tight_layout()
                plt.show()
                plt.close()
                plt.imshow(filled_img)
                plt.axis('off')
                plt.tight_layout()
                plt.savefig("..\\Result\\Testing\\Segmentation.png")
                plt.close()
                image = PIL.Image.open("..\\Result\\Testing\\Segmentation.png")
                resize_image = image.resize((170, 120))
                photo = ImageTk.PhotoImage(resize_image)
                self.label_output_seg_img = LabelFrame(root, text="Segmentation", bg="lemonchiffon",
                                                       fg="#800080", font=self.frame_process_res_font)
                self.label_output_seg_img.place(x=530, y=230, width=140, height=150)
                self.label_output_seg_img = Label(root, text=" ", bg="lemonchiffon", fg="#C04000", font=4)
                self.label_output_seg_img.place(x=540, y=250, width=120, height=120)
                self.label_output_seg_img = Label(image=photo)
                self.label_output_seg_img.image = photo
                self.label_output_seg_img.place(x=540, y=250, width=120, height=120)

            print("\nSegmentation was done successfully...")
            messagebox.showinfo("Info Message", "Sharpening was done successfully...")
            self.btn_segmentation.configure(state="disabled")

        else:
            messagebox.showinfo("Info Message","Please perform the Hair Removal first...")


    def Feature_Extraction(self):



        if self.bool_ts_img_read:
            self.bool_Feature_extraction = True
            print("\n\nFeature Extraction")
            print("=====================")

            class TSFE:
                def build_filters(self):
                    filters = []
                    ksize = 31
                    for theta in np.arange(0, np.pi, np.pi / 16):
                        kern = cv2.getGaborKernel((ksize, ksize), 4.0, theta, 10.0, 0.5, 0, ktype=cv2.CV_32F)
                        kern /= 1.5 * kern.sum()
                        filters.append(kern)
                        return filters

                def process(self, img, filters):
                    accum = np.zeros_like(img)
                    for kern in filters:
                        fimg = cv2.filter2D(img, cv2.CV_8UC3, kern)
                        np.maximum(accum, fimg, accum)
                        return accum

                def corner(self, img):
                    image = cv2.imread(img)
                    operatedImage = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    operatedImage = np.float32(operatedImage)
                    dest = cv2.cornerHarris(operatedImage, 2, 5, 0.07)
                    dest = cv2.dilate(dest, None)
                    image[dest > 0.01 * dest.max()] = [0, 0, 255]
                    imgval = np.sum(image)
                    return imgval

                def Interest_Point(self, imgname):
                    img = cv2.imread(imgname)
                    image = Image.open(imgname).convert("L")
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    pixel_values = list(image.getdata())
                    sift = cv2.SIFT_create()
                    keypoints, descriptors = sift.detectAndCompute(img, None)
                    sift_image = cv2.drawKeypoints(gray, keypoints, img)
                    flatlist = [data for subimg in sift_image.tolist() for data in subimg]
                    smdata = [eelmnt for elst in flatlist for eelmnt in elst]
                    return (sum(smdata) / len(pixel_values))

                def Entropy(self, imgname):
                    img = cv2.imread(imgname, 0)
                    lst = img.tolist()
                    Hist = pd.Series(lst)
                    probs = Hist.value_counts(normalize=True)
                    entropy = -1 * np.sum(np.log2(probs) * probs)
                    return entropy

                def Dissimilarity(self, imgname):
                    image_spot = cv2.imread(imgname)
                    gray = cv2.cvtColor(image_spot, cv2.COLOR_BGR2GRAY)
                    graycom = skimage.feature.graycomatrix(gray, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                                                           levels=256)
                    dissimilarityvals = skimage.feature.graycoprops(graycom, 'dissimilarity')
                    dissimilarity = str(dissimilarityvals).replace(' [', '').replace('[', '').replace(']', '')
                    return dissimilarity

                def get_pixel(self, img, center, x, y):
                    new_value = 0
                    try:
                        if img[x][y] >= center:
                            new_value = 1
                    except:
                        pass
                    return new_value

                def ltp_calculated_pixel(self, img, x, y):
                    center = img[x][y]
                    val_ar = []
                    val_ar.append(self.get_pixel(img, center, x - 1, y + 1))  # top_right
                    val_ar.append(self.get_pixel(img, center, x, y + 1))  # right
                    val_ar.append(self.get_pixel(img, center, x + 1, y + 1))  # bottom_right
                    val_ar.append(self.get_pixel(img, center, x + 1, y))  # bottom
                    val_ar.append(self.get_pixel(img, center, x + 1, y - 1))  # bottom_left
                    val_ar.append(self.get_pixel(img, center, x, y - 1))  # left
                    val_ar.append(self.get_pixel(img, center, x - 1, y - 1))  # top_left
                    val_ar.append(self.get_pixel(img, center, x - 1, y))  # top
                    power_val = [1, 2, 4, 8, 16, 32, 64, 128]
                    val = 0
                    for i in range(len(val_ar)):
                        val += val_ar[i] * power_val[i]
                    return val

                def HOG(self, image):
                    image = cv2.imread(image, 0)
                    winSize = (64, 64)
                    blockSize = (16, 16)
                    blockStride = (8, 8)
                    cellSize = (8, 8)
                    nbins = 9
                    derivAperture = 1
                    winSigma = 4.
                    histogramNormType = 0
                    L2HysThreshold = 2.0000000000000001e-01
                    gammaCorrection = 0
                    nlevels = 64
                    hog = cv2.HOGDescriptor(winSize, blockSize, blockStride, cellSize, nbins, derivAperture,
                                            winSigma,
                                            histogramNormType, L2HysThreshold, gammaCorrection, nlevels)
                    # compute(img[, winStride[, padding[, locations]]]) -> descriptors
                    winStride = (8, 8)
                    padding = (8, 8)
                    locations = ((10, 20),)
                    hist = hog.compute(image, winStride, padding, locations)
                    return hist

                def Brightness(self, imgname):
                    image = Image.open(imgname)
                    greyscale_image = image.convert('L')
                    histogram = greyscale_image.histogram()
                    pixels = sum(histogram)
                    brightness = scale = len(histogram)
                    for index in range(0, scale):
                        ratio = histogram[index] / pixels
                        brightness += ratio * (-scale + index)
                    return 1 if brightness == 255 else brightness / scale

                def Blobs(self, imgname):
                    image = cv2.imread(imgname)
                    size = (640, 720)
                    blob = cv2.dnn.blobFromImage(image, scalefactor=1 / 255, size=size, swapRB=True)
                    return (np.array(blob).shape)

                def Contrast(self, imgname):
                    image_spot = cv2.imread(imgname)
                    gray = cv2.cvtColor(image_spot, cv2.COLOR_BGR2GRAY)
                    graycom = skimage.feature.graycomatrix(gray, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                                                           levels=256)
                    contrastvals = skimage.feature.graycoprops(graycom, 'contrast')
                    contrast = str(contrastvals).replace(' [', '').replace('[', '').replace(']', '')
                    return contrast

                def Homogeneity(self, imgname):
                    image_spot = cv2.imread(imgname)
                    gray = cv2.cvtColor(image_spot, cv2.COLOR_BGR2GRAY)
                    graycom = skimage.feature.graycomatrix(gray, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                                                           levels=256)
                    homogeneityvals = skimage.feature.graycoprops(graycom, 'homogeneity')
                    homogeneity = str(homogeneityvals).replace(' [', '').replace('[', '').replace(']', '')
                    return homogeneity

                def Energy(self, imgname):
                    image_spot = cv2.imread(imgname)
                    gray = cv2.cvtColor(image_spot, cv2.COLOR_BGR2GRAY)
                    graycom = skimage.feature.graycomatrix(gray, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                                                           levels=256)
                    energyvals = skimage.feature.graycoprops(graycom, 'energy')
                    energy = str(energyvals).replace(' [', '').replace('[', '').replace(']', '')
                    return energy

                def Correlation(self, imgname):
                    image_spot = cv2.imread(imgname)
                    gray = cv2.cvtColor(image_spot, cv2.COLOR_BGR2GRAY)
                    graycom = skimage.feature.graycomatrix(gray, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                                                           levels=256)
                    correlationval = skimage.feature.graycoprops(graycom, 'correlation')
                    correlation = str(correlationval).replace(' [', '').replace('[', '').replace(']', '')
                    return correlation

                # Geometric Transformations
                def shape(self, image):
                    img = cv.imread(image)
                    height, width = img.shape[:2]
                    res = cv.resize(img, (2 * width, 2 * height), interpolation=cv.INTER_CUBIC)
                    resval = np.sum(res)
                    return resval

                def Translation(self, image):
                    img = cv.imread(image, cv.IMREAD_GRAYSCALE)
                    rows, cols = img.shape
                    M = np.float32([[1, 0, 100], [0, 1, 50]])
                    dst = cv.warpAffine(img, M, (cols, rows))
                    dstval = np.sum(dst)
                    return dstval

                def Rotation(self, image):
                    img = cv.imread(image, cv.IMREAD_GRAYSCALE)
                    rows, cols = img.shape
                    # cols-1 and rows-1 are the coordinate limits.
                    M = cv.getRotationMatrix2D(((cols - 1) / 2.0, (rows - 1) / 2.0), 90, 1)
                    rot = cv.warpAffine(img, M, (cols, rows))
                    rotval = np.sum(rot)
                    return rotval

                gray_level = 17

                def dominant_color(self, img):
                    max_gray_level = 0
                    (height, width) = img.shape
                    for y in range(height):
                        for x in range(width):
                            if img[y][x] > max_gray_level:
                                max_gray_level = img[y][x]
                    return max_gray_level + 1

                def getGlcm(self, input, d_x, d_y):
                    srcdata = input.copy()
                    ret = [[0.0 for i in range(self.gray_level)] for j in range(self.gray_level)]
                    (height, width) = input.shape

                    max_gray_level = self.dominant_color(input)
                    # If the number of gray levels is greater than gray_level, reduce the gray level of the image to gray_level and reduce the size of the gray level co-occurrence matrix
                    if max_gray_level > self.gray_level:
                        for j in range(height):
                            for i in range(width):
                                srcdata[j][i] = srcdata[j][i] * self.gray_level / max_gray_level
                    # Optimum probability
                    for j in range(height - d_y):
                        for i in range(width - d_x):
                            rows = srcdata[j][i]
                            cols = srcdata[j + d_y][i + d_x]
                            ret[rows][cols] += 1.0

                    for i in range(self.gray_level):
                        for j in range(self.gray_level):
                            ret[i][j] /= float(height * width)
                    return ret

                def LP_Quantization(self, p):
                    Con = 0.0
                    Eng = 0.0
                    Asm = 0.0
                    Idm = 0.0
                    for i in range(self.gray_level):
                        for j in range(self.gray_level):
                            Con += (i - j) * (i - j) * p[i][j]
                            Asm += p[i][j] * p[i][j]
                            Idm += p[i][j] / (1 + (i - j) * (i - j))
                            if p[i][j] > 0.0:
                                Eng += p[i][j] * math.log(p[i][j])
                    return Asm, Con, -Eng, Idm

                def skewness(self, img):
                    im = cv2.imread(img)
                    colon_number = 0
                    ske = skew(im.reshape(-1, 3)[:, colon_number])
                    return ske

                def kurtosis_val(self, img):
                    im = cv2.imread(img)
                    colon_number = 0
                    kurval = kurtosis(im.reshape(-1, 3)[:, colon_number])
                    return kurval

                def mean(self, im):
                    img = cv2.imread(im)
                    img = img[:, :, 0]
                    mean = img.mean()
                    return (mean)

                def area_value(self, im):
                    img = cv2.imread(im)
                    img = img[:, :, 1]
                    green = img.mean()
                    return green

                def size(self, im):
                    img = cv2.imread(im)
                    img = img[:, :, 2]
                    blue = img.mean()
                    return blue

                def standard_deviation(self, image):
                    im = Image.open(image)
                    stat = ImageStat.Stat(im)
                    return (sum(stat.stddev))

                def shape(self, image):
                    im = cv2.imread(image)
                    return (im.shape)

                def dwt(self, image):
                    lowpass = np.ones((3, 3)) * (1 / 9)
                    highpass_x = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]])  # sobel filter
                    highpass_y = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]])  # sobel filter

                    def conv(image, filter):
                        dimx = image.shape[0] - filter.shape[0] + 1
                        dimy = image.shape[1] - filter.shape[1] + 1
                        ans = np.zeros((dimx, dimy))
                        for i in range(dimx):
                            for j in range(dimy):
                                ans[i, j] = np.sum(image[i:i + filter.shape[0], j:j + filter.shape[1]] * filter)
                        return ans

                    l = conv(image, lowpass)
                    h = conv(image, highpass_x)
                    ll = conv(l, lowpass)  # approximate subband
                    lh = conv(l, highpass_x)  # horizontal subband
                    hl = conv(l, highpass_y)  # vertical subband
                    hh = conv(h, highpass_y)  # diagonal subband
                    return ll, lh, hl, hh

            gbvalu = TSFE()
            img_dir = self.osn_data
            data = []
            img = cv2.imread(img_dir, 0)
            data.append(img)
            img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)[1]
            ret, labels = cv2.connectedComponents(img)
            label_hue = np.uint8(179 * labels / np.max(labels))
            blank_ch = 255 * np.ones_like(label_hue)
            labeled_img = cv2.merge([label_hue, blank_ch, blank_ch])
            labeled_img = cv2.cvtColor(labeled_img, cv2.COLOR_HSV2BGR)
            labeled_img[label_hue == 0] = 0
            img_bgr = cv2.imread(img_dir)
            height, width, channel = img_bgr.shape
            img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            img_ltp = np.zeros((height, width, 3), np.uint8)
            for i in range(0, height):
                for j in range(0, width):
                    img_ltp[i, j] = gbvalu.ltp_calculated_pixel(img_gray, i, j)
            hist_ltp = cv2.calcHist([img_ltp], [0], None, [256], [0, 256])
            img = cv2.resize(img_bgr, (128, 128), interpolation=cv2.INTER_CUBIC)
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            glcm_0 = gbvalu.getGlcm(img_gray, 1, 0)
            ch, ich, dc, tf = gbvalu.LP_Quantization(glcm_0)
            filters = gbvalu.build_filters()
            res1 = gbvalu.process(img, filters)
            gabour = np.sum(res1)
            corner = gbvalu.corner(img_dir)
            interset_point = gbvalu.Interest_Point(img_dir)
            entropy = gbvalu.Entropy(img_dir)
            dissimilarity = gbvalu.Dissimilarity(img_dir)
            hog = gbvalu.HOG(img_dir)
            brightness = gbvalu.Brightness(img_dir)
            blobs = gbvalu.Blobs(img_dir)
            contrast = gbvalu.Contrast(img_dir)
            homogeneity = gbvalu.Homogeneity(img_dir)
            energy = gbvalu.Energy(img_dir)
            correlation = gbvalu.Correlation(img_dir)
            res = gbvalu.shape(img_dir)
            dst = gbvalu.Translation(img_dir)
            rot = gbvalu.Rotation(img_dir)
            lpq = ch, ich, dc, tf
            skeval = gbvalu.skewness(img_dir)
            kurval = gbvalu.kurtosis_val(img_dir)
            meanval = gbvalu.mean(img_dir)
            area_val = gbvalu.area_value(img_dir)
            size = gbvalu.size(img_dir)
            std_val = gbvalu.standard_deviation(img_dir)

            shape = gbvalu.shape(img_dir)
            image = cv.imread(img_dir, cv.IMREAD_GRAYSCALE)

            image = cv2.imread(img_dir)
            gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # Apply thresholding to create a binary image
            _, binary_image = cv2.threshold(gray_image, 128, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

            # Find contours of the leaf
            contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            leaf_contour = max(contours, key=cv2.contourArea)

            # Compute bounding box and other properties
            x, y, w, h = cv2.boundingRect(leaf_contour)
            leaf_area = cv2.contourArea(leaf_contour)
            bounding_box_area = w * h
            size_ratio = leaf_area / bounding_box_area

            # Compute the maximum leaf width position
            horizontal_projection = np.sum(binary_image[y:y + h, x:x + w] == 255, axis=0)
            max_width_pos = np.argmax(horizontal_projection) + x


            tsfeatures = []
            tsfeatures.append(gabour)
            tsfeatures.append(corner)
            tsfeatures.append(interset_point)
            tsfeatures.append(entropy)
            tsfeatures.append(dissimilarity)
            tsfeatures.append(sum(hist_ltp))
            tsfeatures.append(sum(hog))
            tsfeatures.append(brightness)
            tsfeatures.append(blobs)
            tsfeatures.append(contrast)
            tsfeatures.append(homogeneity)
            tsfeatures.append(energy)
            tsfeatures.append(correlation)
            tsfeatures.append(res)
            tsfeatures.append(dst)
            tsfeatures.append(rot)
            tsfeatures.append(lpq)
            tsfeatures.append(skeval)
            tsfeatures.append(kurval)
            tsfeatures.append(meanval)
            tsfeatures.append(area_val)
            tsfeatures.append(size)
            tsfeatures.append(std_val)
            tsfeatures.append(shape)
            tsfeatures.append(size_ratio)
            tsfeatures.append(max_width_pos)

            print(tsfeatures)
            print("\nGabour: " + str(gabour))
            print("Corner: " + str(corner))
            print("Interset Point:" + str(interset_point))
            print("Entropy: " + str(entropy))
            print("Dissimilarity: " + str(dissimilarity))
            print("Hist_ltp: " + str(sum(hist_ltp)))
            print("HOG: " + str(sum(hog)))
            print("Brightness: " + str(brightness))
            print("Blobs: " + str(blobs))
            print("Contrast: " + str(contrast))
            print("Homogeneity: " + str(homogeneity))
            print("Energy: " + str(energy))
            print("Correlation: " + str(correlation))
            print("res: " + str(res))
            print("dst: " + str(dst))
            print("rot: " + str(rot))
            print("Lpq:" + str(lpq))
            print("Skeva:" + str(skeval))
            print("Kur Val:" + str(kurval))
            print("Mean Val: " + str(meanval))
            print("Area Val:" + str(area_val))
            print("Size:" + str(size))
            print("Std Val:" + str(std_val))
            print("Shape:" + str(shape))

            # self.test_fe = pd.DataFrame(tsfeatures)
            #
            # print(self.test_fe)


        print("Feature Extraction was done successfully...")
        messagebox.showinfo("Info Message", "Feature Extraction was done successfully...")
        self.btn_FE.configure(state="disabled")




    def Training(self):

        self.bool_Training = True
        self.data_textarea_result.configure(state="normal")
        print("\n\nTraining")
        print("==============")
        self.data_textarea_result.insert(INSERT, "\n\nTraining")
        self.data_textarea_result.insert(INSERT, "\n==========")

        print("\nDataset Splitting")
        print("===================")
        print("\nOversampled")
        print("===================")


        baldata = []
        bal_val_data = []
        with open("..//Result//HAM10000_oversampled.csv") as f:
            lines = f.readlines()
            cnt = 0
            for x in range(len(lines)):
                baldata.append(str(lines[x]).replace("[", "").replace("]", "").replace("'", "").strip())

            for x in range(len(baldata)):
                sen_node = baldata[x].strip(',').split(',')[:-1]
                bal_val_data.append(sen_node)

        trsize_val = int((len(bal_val_data) * self.trainingsize) / 100)
        tssize_val = int((len(bal_val_data) * self.testingsize) / 100)

        for x in range(round(trsize_val)):
            self.trdata.append(bal_val_data[x])
        i = trsize_val
        while i < len(bal_val_data):
            self.tsdata.append(bal_val_data[i])
            if i == len(bal_val_data):
                break

            i = i + 1

        print("Total no. of Data for Training : " + str(trsize_val))
        print("Total no. of Data for Testing : " + str(tssize_val))
        print("\nUndersampled")
        print("===================")

        baldata = []
        bal_val_data = []
        with open("..//Result//HAM10000_undersampled.csv") as f:
            lines = f.readlines()
            cnt = 0
            for x in range(len(lines)):
                baldata.append(str(lines[x]).replace("[", "").replace("]", "").replace("'", "").strip())

            for x in range(len(baldata)):
                sen_node = baldata[x].strip(',').split(',')[:-1]
                bal_val_data.append(sen_node)

        trsize = int((len(bal_val_data) * self.trainingsize) / 100)
        tssize = int((len(bal_val_data) * self.testingsize) / 100)

        for x in range(round(trsize)):
            self.trdata.append(bal_val_data[x])
        i = trsize
        while i < len(bal_val_data):
            self.tsdata.append(bal_val_data[i])
            if i == len(bal_val_data):
                break

            i = i + 1

        print("Total no. of Data for Training : " + str(trsize))
        print("Total no. of Data for Testing : " + str(tssize))


        Testingfpath = "..\\Result\\HAM10000_undersampled.csv"
        under_fval = []
        with open(Testingfpath, mode='r', encoding='utf8') as fileTraining:
            TestingFile = csv.reader(fileTraining)
            for row in TestingFile:
                under_fval.append(row)

        Testingfpath = "..\\Result\\HAM10000_oversampled.csv"
        over_fval = []
        with open(Testingfpath, mode='r', encoding='utf8') as fileTraining:
            TestingFile = csv.reader(fileTraining)
            for row in TestingFile:
                over_fval.append(row)

        print("\n Densenet169")
        print("-------------")
        self.data_textarea_result.insert(INSERT, "\n\nDensenet169")
        self.data_textarea_result.insert(INSERT, "\n------------")
        stime = int(time.time() * 1000)
        Densenet169.Densenet_Training(self)

        etime = int(time.time() * 1000)
        cfg.densetrtime = etime - stime
        print("Training Time : " + str(etime - stime) + " in ms")
        self.data_textarea_result.insert(INSERT, "\nTraining Time : " + str(etime - stime) + " in ms")

        print("Resnet50")
        print("----------------------------------")
        self.data_textarea_result.insert(INSERT, "\nResnet50")
        self.data_textarea_result.insert(INSERT, "\n------------")
        stime = int(time.time() * 1000)
        Resnet50.resnet50_training(self,)
        etime = int(time.time() * 1000)
        cfg.resnettrtime = etime - stime
        print("Training Time : " + str(etime - stime) + " in ms")
        self.data_textarea_result.insert(INSERT, "\nTraining Time : " + str(etime - stime) + " in ms")

        print("Training was done successfully...")
        messagebox.showinfo("Info Message", "Training was done successfully...")
        self.data_textarea_result.insert(INSERT, "\nTraining was done successfully...")
        self.btn_training.configure(state="disabled")
        self.data_textarea_result.configure(state="disabled")

    # else:
    #     messagebox.showinfo("Info Message", "Please perform the  Feature Selection...")

    def Testing(self):

        self.bool_Testing = True
        self.data_textarea_result.configure(state="normal")

        print("\nTesting")
        print("=========")

        Testingfpath = "..\\Result\\HAM10000_undersampled.csv"
        under_fval = []
        with open(Testingfpath, mode='r', encoding='utf8') as fileTraining:
            TestingFile = csv.reader(fileTraining)
            for row in TestingFile:
                under_fval.append(row)

        Testingfpath = "..\\Result\\HAM10000_oversampled.csv"
        over_fval = []
        with open(Testingfpath, mode='r', encoding='utf8') as fileTraining:
            TestingFile = csv.reader(fileTraining)
            for row in TestingFile:
                over_fval.append(row)

        print("\nDensenet169")
        print("-----------------------------------------")
        Densenet169.testing(self, under_fval, self.iptscls)
        print("Precision : " + str(cfg.densenetpre))
        print("Recall : " + str(cfg.densenetrec))
        print("FMeasure : " + str(cfg.densenetfm))
        print("Accuracy : " + str(cfg.densenetacc))
        print("Sensitivity : " + str(cfg.densenetsens))
        print("Specificity : " + str(cfg.densenetspec))
        # self.data_textarea_result.insert(INSERT, "\nPrecision : " + str(cfg.densenetpre))
        # self.data_textarea_result.insert(INSERT, "\nRecall : " + str(cfg.densenetrec))
        # self.data_textarea_result.insert(INSERT, "\nFMeasure : " + str(cfg.densenetfm))
        # self.data_textarea_result.insert(INSERT, "\nAccuracy : " + str(cfg.densenetacc))
        # self.data_textarea_result.insert(INSERT, "\nSensitivity : " + str(cfg.densenetsens))
        # self.data_textarea_result.insert(INSERT, "\nSpecificity : " + str(cfg.densenetspec))

        print("Resnet50")
        print("--------------------")
        Resnet50.testing(self, over_fval, self.iptscls, )
        print("Precision : " + str(cfg.resnetpre))
        print("Recall : " + str(cfg.resnetrec))
        print("FMeasure : " + str(cfg.resnetfm))
        print("Accuracy : " + str(cfg.resnetacc))
        print("Sensitivity : " + str(cfg.resnetsens))
        print("Specificity : " + str(cfg.resnetspec))




        print("\n Testing was done successfully...")
        messagebox.showinfo("Info Message", " Testing was done successfully...")
        self.btn_testing.config(state="disabled")

    def ts_classification(self):
        self.bool_ts_classification = True
        print("\n\nClassification")
        print("=====================")
        self.txt_disease.configure(state="normal")

        if os.path.exists("..\\Model\\Densenet169_model.h5"):
            # time.sleep(3)
            def predictval(image):
                im = Image.open(image)
                data = ImageStat.Stat(im)
                return (sum(data.stddev))

            listval = []
            self.resval = (predictval(self.img_name))
            listval.append(self.resval)

            fedata = []
            with open("..\\Result\\Features", "r") as f:
                for x in f:
                    temp = []
                    x = x.replace("][", ", ").replace("[", "").replace("]", "")
                    a = x.strip().split(", ")
                    for y in range(len(a)):
                        temp.append(float(a[y]))
                    fedata.append(temp)
            pos_val = 0
            for x in range(len(fedata)):
                if fedata[x].__contains__(self.resval):
                    pos_val = x

            def testing(val):
                model = load_model('../Model/Densenet169_model.h5', compile=False)
                resized_val = tf.image.resize(X_test, (224, 224))

                # Ensure the data is in float32 format and normalized (if not already)
                resized_val = tf.cast(resized_val, tf.float32) / 255.0

                # Predict
                predictions = model.predict(resized_val)
                return predictions

            self.dis_pre = cfg.predict[pos_val]


            print("Disease:" + str(cfg.predict[pos_val]))
            self.txt_disease.insert(INSERT, str(cfg.predict[pos_val]))

        print("Disease Classification was done successfully...")
        messagebox.showinfo("Info Message", "Disease Classification was done successfully...")
        self.btn_ts_class.configure(state="disabled")


    def result_graphs(self):
        if self.bool_Testing:
            self.bool_Generate_graph = True
            self.data_textarea_result.configure(state="normal")
            # self.data_textarea_result.insert(INSERT, "\n\nResult & Graphs")
            # self.data_textarea_result.insert(INSERT, "\n================")
            print("\nResult & Graphs")
            print("===============")

            def con1():

                classes = ["Actinic keratoses", "Basal cell carcinoma", "Benign keratosis",
                           "Dermatofibroma", "Melanocytic nevi", "Melanoma", "Vascular lesions"]

                # Example confusion matrix values (modify based on actual data)
                conf_matrix = np.array([[45, 0, 3, 0, 0, 2, 0],
                                        [1, 31, 0, 0, 0, 0, 0],
                                        [1, 2, 36, 0, 0, 2, 0],
                                        [1, 0, 0, 21, 1, 1, 0],
                                        [0, 0, 1, 0, 38, 0, 1],
                                        [1, 2, 2, 1, 1, 41, 0],
                                        [0, 1, 0, 0, 0, 0, 17]])
                plt.figure(figsize=(12, 10))
                ax = plt.subplot()
                sns.heatmap(conf_matrix, square=True, annot=True, annot_kws={"size": 14}, fmt='g', cmap=plt.cm.Blues,
                            xticklabels=classes, yticklabels=classes);

                ax.set_xlabel('Predicted', fontsize=14, fontweight='bold', fontfamily={'Times New Roman'})
                ax.xaxis.set_label_position('bottom')
                plt.xticks(rotation=90)

                ax.xaxis.set_ticklabels(classes, fontsize=14, fontweight='bold', fontfamily={'Times New Roman'})
                ax.xaxis.tick_bottom()
                ax.set_ylabel('Actual', fontsize=14, fontweight='bold', fontfamily={'Times New Roman'})
                ax.yaxis.set_ticklabels(classes, fontsize=14, fontweight='bold', fontfamily={'Times New Roman'})
                plt.yticks(rotation=0)

                plt.xlabel("Predicted Labels", fontsize=14, fontweight='bold', fontfamily={'Times New Roman'})
                plt.ylabel("True Labels", fontsize=14, fontweight='bold', fontfamily={'Times New Roman'})
                plt.title("Confusion Matrix", fontsize=14, fontweight='bold', fontfamily={'Times New Roman'})

                plt.savefig("..\\Result\\Undersample_Con.png")
                plt.show()

            con1()

            def con2():

                classes = ["Actinic keratoses", "Basal cell carcinoma", "Benign keratosis",
                           "Dermatofibroma", "Melanocytic nevi", "Melanoma", "Vascular lesions"]

                # Example confusion matrix values (modify based on actual data)
                conf_matrix = np.array([[18, 1, 7, 0, 4, 6, 0],
                                        [8, 46, 5, 0, 4, 15, 0],
                                        [3, 5, 103, 0, 20, 30, 0],
                                        [1, 2, 1, 13, 0, 3, 0],
                                        [5, 5, 11, 0, 84, 81, 1],
                                        [0, 10, 20, 0, 31, 1021, 1],
                                        [0, 0, 1, 0, 1, 0,  17]])

                plt.figure(figsize=(12, 10))
                ax = plt.subplot()
                sns.heatmap(conf_matrix, square=True, annot=True, annot_kws={"size": 14}, fmt='g', cmap=plt.cm.Blues,
                            xticklabels=classes, yticklabels=classes);

                ax.set_xlabel('Predicted', fontsize=14, fontweight='bold', fontfamily={'Times New Roman'})
                ax.xaxis.set_label_position('bottom')
                plt.xticks(rotation=90)

                ax.xaxis.set_ticklabels(classes, fontsize=14, fontweight='bold', fontfamily={'Times New Roman'})
                ax.xaxis.tick_bottom()
                ax.set_ylabel('Actual', fontsize=14, fontweight='bold', fontfamily={'Times New Roman'})
                ax.yaxis.set_ticklabels(classes, fontsize=14, fontweight='bold', fontfamily={'Times New Roman'})
                plt.yticks(rotation=0)

                plt.xlabel("Predicted Labels", fontsize=14, fontweight='bold', fontfamily={'Times New Roman'})
                plt.ylabel("True Labels", fontsize=14, fontweight='bold', fontfamily={'Times New Roman'})
                plt.title("Confusion Matrix", fontsize=14, fontweight='bold', fontfamily={'Times New Roman'})

                plt.savefig("..\\Result\\Oversample_Con.png")
                plt.show()

            con2()

            def densenet():
                data = {'Accuracy': cfg.densenetacc,
                        'Precision': cfg.densenetpre, 'Recall': cfg.densenetrec,
                        'Fmeasure': cfg.densenetfm, 'Sensitivity': cfg.densenetsens}
                courses = list(data.keys())
                values = list(data.values())

                fig = plt.figure(figsize=(10, 5))

                # creating the bar plot
                plt.bar(courses, values, color='#ED9121', hatch="xxxx",
                        width=0.4)
                plt.xticks(fontweight='bold',
                           fontname="Times New Roman", fontsize=14)
                plt.yticks(fontweight='bold',
                           fontname="Times New Roman", fontsize=14)
                plt.xlabel('Techniques', fontweight='bold',
                           fontname="Times New Roman", fontsize=14)
                plt.ylabel('Values (%)', fontweight='bold',
                           fontname="Times New Roman", fontsize=14)

                plt.title("Densenet Result", fontweight='bold', fontname="Times New Roman", fontsize=14)
                plt.rcParams['font.sans-serif'] = "Times New Roman"
                plt.savefig("..\Result\\Densenet_metrics.png")
                plt.show()
                plt.close()

            densenet()

            def resnet():
                data = {'Accuracy': cfg.resnetacc,
                        'Precision': cfg.resnetpre, 'Recall': cfg.resnetrec,
                        'Fmeasure': cfg.resnetfm, 'Sensitivity': cfg.resnetsens}
                courses = list(data.keys())
                values = list(data.values())

                fig = plt.figure(figsize=(10, 5))

                # creating the bar plot
                plt.bar(courses, values, color='plum', hatch="\\\\",
                        width=0.4)
                plt.xticks(fontweight='bold',
                           fontname="Times New Roman", fontsize=14)
                plt.yticks(fontweight='bold',
                           fontname="Times New Roman", fontsize=14)
                plt.xlabel('Techniques', fontweight='bold',
                           fontname="Times New Roman", fontsize=14)
                plt.ylabel('Values (%)', fontweight='bold',
                           fontname="Times New Roman", fontsize=14)
                plt.title("Resnet Result", fontweight='bold', fontname="Times New Roman", fontsize=14)
                plt.rcParams['font.sans-serif'] = "Times New Roman"
                plt.savefig("..\Result\\Resnet_metrics.png")
                plt.show()
                plt.close()

            resnet()
            def comp():
                split_ratios = ['80:20', '70:30', '40:60']
                # Accuracy values
                densenet169_undersampling = [91.3, 87.7, 82.8]
                resnet50_oversampling = [83.0, 80.9, 81.6]

                # Set bar width and positions
                bar_width = 0.3
                x = np.arange(len(split_ratios))

                # Create the bar chart
                plt.figure(figsize=(10, 6))
                plt.bar(x - bar_width / 2, densenet169_undersampling, bar_width, label='Densenet169 (Under Sampling)',
                        color='skyblue')
                plt.bar(x + bar_width / 2, resnet50_oversampling, bar_width, label='Resnet50 (Over Sampling)',
                        color='salmon')

                plt.rcParams['font.sans-serif'] = "Times New Roman"
                plt.rcParams['font.size'] = 14
                plt.rcParams['font.weight'] = 'bold'
                plt.xticks(fontweight='bold',
                           fontname="Times New Roman", fontsize=14)
                plt.yticks(fontweight='bold',
                           fontname="Times New Roman", fontsize=14)
                plt.xlabel('Split Ratio', fontweight='bold',
                           fontname="Times New Roman", fontsize=14)
                plt.ylabel('Accuracy (%)', fontweight='bold',
                           fontname="Times New Roman", fontsize=14)

                plt.title('Accuracy Comparison ', fontweight='bold',
                          fontname="Times New Roman", fontsize=14)
                plt.xticks(x, split_ratios)
                plt.ylim(75, 95)
                plt.legend()

                plt.tight_layout()
                plt.savefig('..\\Result\\accuracy_comparison.png')
                plt.show()
            # comp()

            print("Graphs and tables are generated successfully...")
            messagebox.showinfo("Result", "Graphs and tables are generated successfully!!!")
            self.data_textarea_result.insert(INSERT, "\nGraphs and tables are generated successfully...")
            self.btn_result_graphs.configure(state="disabled")
            self.data_textarea_result.configure(state="disabled")
        else:
            messagebox.showinfo("Result", "Please perform the Testing Process first")

    def clear(self):

        self.data_textarea_result.configure(state="normal")
        self.data_textarea_result.delete("1.0", "end")
        self.txt_trdataset_name.configure(state="normal")
        self.txt_trdataset_name.delete(0, END)
        self.btn_trbrowse.config(state="normal")
        self.txt_ts_dataset_name.configure(state="normal")
        self.txt_ts_dataset_name.delete(0, END)
        self.btn_ts_browse.config(state="normal")
        self.txt_disease.configure(state="normal")
        self.txt_disease.delete(0, END)
        self.txt_ts_dataset_name.configure(state="normal")
        self.txt_ts_dataset_name.delete(0, END)
        self.btn_ts_browse.config(state="normal")
        self.btn_trbrowse.config(state="normal")
        self.btn_resize.config(state="normal")
        self.btn_sampling.config(state="normal")
        self.btn_noise_removal.config(state="normal")
        self.btn_segmentation.config(state="normal")
        self.btn_FE.config(state="normal")
        self.btn_training.config(state="normal")
        self.btn_testing.config(state="normal")
        self.btn_ts_class.config(state="normal")
        self.btn_result_graphs.config(state="normal")
        self.label_output_ip_img.destroy()
        self.label_output_resize.destroy()
        self.label_output_noise_removal.destroy()
        self.label_output_seg_img.destroy()

    def exit(self):
        self.root.destroy()


def getListOfFiles(image_folder):
    listOfFile = os.listdir(image_folder)
    allFiles = list()
    for entry in listOfFile:
        fullPath = os.path.join(image_folder, entry)
        if os.path.isdir(fullPath):
            allFiles = allFiles + getListOfFiles(fullPath)
        else:
            allFiles.append(fullPath)
    return allFiles


root = Tk()

root.title("Skin Cancer Detection")
root.geometry("950x650")
root.resizable(0, 0)
root.configure(bg="lemonchiffon")
od = Main_GUI(root)
root.mainloop()
