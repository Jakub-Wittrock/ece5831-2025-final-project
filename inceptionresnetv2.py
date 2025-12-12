import os
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, GlobalAveragePooling2D, Layer
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import InceptionResNetV2
import tensorflow as tf

class CustomScaleLayer(Layer):
    def __init__(self, scale=1.0, **kwargs):
        super().__init__(**kwargs)
        self.scale = scale

    def call(self, inputs):
        x1, x2 = inputs   # unpack the two tensors
        return x1 + self.scale * x2

    def get_config(self):
        config = super().get_config()
        config.update({"scale": self.scale})
        return config


class InceptionResNetV2_Trainer:
    def __init__(self, input_shape:tuple=(224, 224, 3), base_path='Sign Images'):
        self.input_shape = input_shape
        self.base_path = base_path
        self.train_path = os.path.join(base_path, 'train')
        self.test_path = os.path.join(base_path, 'Test1')
        self.num_classes = 43
        
        # Options
        self.train_options = {
            "rotation_range": 15,
            "width_shift_range": 0.15,
            "height_shift_range": 0.15,
            "brightness_range": (0.8, 1.2),
            "target_size": input_shape[:2],
            "batch_size": 64
        }
        self.test_options = {
            "rotation_range": 0,
            "width_shift_range": 0,
            "height_shift_range": 0,
            "brightness_range": (1, 1),
            "target_size": input_shape[:2],
            "batch_size": 64
        }

        
        self.classes = {
            0:'Speed limit (20km/h)',
            1:'Speed limit (30km/h)', 
            2:'Speed limit (50km/h)', 
            3:'Speed limit (60km/h)', 
            4:'Speed limit (70km/h)', 
            5:'Speed limit (80km/h)', 
            6:'End of speed limit (80km/h)', 
            7:'Speed limit (100km/h)', 
            8:'Speed limit (120km/h)', 
            9:'No passing', 
            10:'No passing veh over 3.5 tons', 
            11:'Right-of-way at intersection', 
            12:'Priority road', 
            13:'Yield', 
            14:'Stop', 
            15:'No vehicles', 
            16:'Veh > 3.5 tons prohibited', 
            17:'No entry', 
            18:'General caution', 
            19:'Dangerous curve left', 
            20:'Dangerous curve right', 
            21:'Double curve', 
            22:'Bumpy road', 
            23:'Slippery road', 
            24:'Road narrows on the right', 
            25:'Road work', 
            26:'Traffic signals', 
            27:'Pedestrians', 
            28:'Children crossing', 
            29:'Bicycles crossing', 
            30:'Beware of ice/snow',
            31:'Wild animals crossing', 
            32:'End speed + passing limits', 
            33:'Turn right ahead', 
            34:'Turn left ahead', 
            35:'Ahead only', 
            36:'Go straight or right', 
            37:'Go straight or left', 
            38:'Keep right', 
            39:'Keep left', 
            40:'Roundabout mandatory', 
            41:'End of no passing', 
            42:'End no passing veh > 3.5 tons'
        }
        self.classes_count = len(self.classes)

        # Model and Data
        self.model = None
        self.train_generator = None
        self.valid_generator = None
        self.test_generator = None
        self.class_indices = None

    def prepare_generators(self, validation_split=0.2):
        # Training and Validation Generators
        train_datagen = ImageDataGenerator(
            rotation_range=self.train_options["rotation_range"],
            width_shift_range=self.train_options["width_shift_range"],
            height_shift_range=self.train_options["height_shift_range"],
            brightness_range=self.train_options["brightness_range"],
            rescale=1./255,
            validation_split=validation_split
        )
        self.train_generator = train_datagen.flow_from_directory(
            self.train_path,
            target_size=self.train_options["target_size"],
            batch_size=self.train_options["batch_size"],
            class_mode='categorical',
            subset='training'
        )
        self.valid_generator = train_datagen.flow_from_directory(
            self.train_path,
            target_size=self.train_options["target_size"],
            batch_size=self.train_options["batch_size"],
            class_mode='categorical',
            subset='validation'
        )
        self.class_indices = self.train_generator.class_indices

        # Test Generator
        test_datagen = ImageDataGenerator(
            rotation_range=self.test_options["rotation_range"],
            width_shift_range=self.test_options["width_shift_range"],
            height_shift_range=self.test_options["height_shift_range"],
            brightness_range=self.test_options["brightness_range"],
            rescale=1./255
        )
        self.test_generator = test_datagen.flow_from_directory(
            self.test_path,
            target_size=self.test_options["target_size"],
            batch_size=self.test_options["batch_size"],
            class_mode='categorical',
            shuffle=False
        )

    def build_model(self, show_summary=False):
        base_model = InceptionResNetV2(
            weights='imagenet', include_top=False, input_shape=self.input_shape
        )
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(256, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.5)(x)
        predictions = Dense(self.num_classes, activation='softmax')(x)
        self.model = Model(inputs=base_model.inputs, outputs=predictions)

        # Freeze most layers
        for layer in self.model.layers[:-20]:
            layer.trainable = False

        if show_summary and self.model is not None:
            self.model.summary()
        return self.model

    def train(self, name: str = "inceptionresnetv2", epochs=10, save_path='network_models', initial_learn_rate=1e-4):
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        
        if self.train_generator is None or self.valid_generator is None:
            self.prepare_generators()

        print("Starting training...")


        self.build_model()

        self.model.compile(
            loss='categorical_crossentropy',
            optimizer=Adam(learning_rate=initial_learn_rate),
            metrics=['accuracy']
        )

        history = self.model.fit(
            self.train_generator,
            epochs=epochs,
            validation_data=self.valid_generator
        )
        accuracy = history.history['accuracy'][-1]
        date_str = datetime.today().strftime('%Y-%m-%d')
        model_filename = f"{name}(acc={accuracy:.4f})(date={date_str}).h5"
        model_path = os.path.join(save_path, model_filename)
        self.model.save(model_path)
        print(f"Trained model saved at: {model_path}")
        print(f"Final training accuracy: {accuracy:.4f}")

    def load_model(self, model_path):
        self.model = load_model(model_path,custom_objects={'CustomScaleLayer': CustomScaleLayer})
        print(f"Loaded model from: {model_path}")

    def predict(self, img_path):
        if self.model is None:
            raise ValueError("Model not loaded or built.")
        if self.test_generator is None:
            self.prepare_generators()

        img = load_img(img_path, target_size=self.input_shape[:2])
        x = img_to_array(img) / 255.0
        x = np.expand_dims(x, axis=0)
        pred = self.model.predict(x)
        class_index = np.argmax(pred)
        class_name = self._map_generator_label_to_class_name(class_index)
        print(f"Predicted class: {class_name} (index: {class_index})")
        return class_index, class_name


    def get_confusion_matrix(self):
        if self.model is None:
            raise ValueError("Model not loaded or built.")
        if self.test_generator is None:
            self.prepare_generators()

        folder_to_gen_idx = self.test_generator.class_indices
        idx_to_class = {v: k for k, v in folder_to_gen_idx.items()}
        class_labels = [idx_to_class[idx] for idx in range(len(idx_to_class))]

        y_true = []
        y_pred = []
        steps = int(np.ceil(self.test_generator.samples / self.test_generator.batch_size))
        for i in range(steps):
            images, labels = next(self.test_generator)
            preds = self.model.predict(images)
            true_gen_idx = np.argmax(labels, axis=1)
            pred_gen_idx = np.argmax(preds, axis=1)
            y_true.extend(true_gen_idx)
            y_pred.extend(pred_gen_idx)

        plt.figure(figsize=(20, 20))
        cm = confusion_matrix(y_true, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)
        disp.plot(cmap=plt.cm.Blues, xticks_rotation='vertical', text_kw={'fontsize': 5})
        plt.title('Confusion Matrix', fontsize=18)
        disp.ax_.set_xticklabels(class_labels, rotation=90, fontsize=8)
        disp.ax_.set_yticklabels(class_labels, fontsize=8)
        plt.show()

    def evaluate(self):
        if self.model is None:
            raise ValueError("Model not loaded or built.")
        if self.test_generator is None:
            self.prepare_generators()
        loss, acc = self.model.evaluate(self.test_generator)
        print('-'*20)
        print('Test loss:', loss)
        print('Test accuracy:', acc)
        print('-'*20)

    def _map_generator_label_to_class_name(self, label_idx: int) -> str | None:
    
        # Get folder-to-generator-index mapping (e.g. {'0': 0, '1': 1, ..., '42': 42})
        folder_to_gen_idx = self.test_generator.class_indices

        # Reverse: assigned_index -> folder_name
        gen_idx_to_folder_name = {idx: folder for folder, idx in folder_to_gen_idx.items()}

        # Get the folder_name (e.g. '7')
        folder_name = gen_idx_to_folder_name.get(label_idx, None)
        if folder_name is None:
            return "Unknown class"
        
        # Find corresponding class description
        try:
            class_int_label = int(folder_name)
            class_name = self.classes.get(class_int_label, folder_name)
        except ValueError:
            class_name = folder_name  # if folders aren't named as ints

        return class_name

if __name__ == '__main__':
    # Example usage (update paths as needed)
    base_path = r'/home/icespy/Documents/ECE_5831/SignDataset'
    save_path = os.path.join(base_path, "network_models")

    net = InceptionResNetV2Net_Trainer(base_path=base_path)
    net.prepare_generators()

    net.build_model(show_summary=True)
    net.train(name="inceptionresnetv2", epochs=8, save_path=save_path, initial_learn_rate=1e-4)

    net.evaluate()
    net.get_confusion_matrix()