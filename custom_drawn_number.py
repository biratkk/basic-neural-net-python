import tkinter as tk
from PIL import Image, ImageDraw
import numpy as np

class DrawingApp:
    def __init__(self, width=280, height=280):
        self.width = width
        self.height = height
        self.drawing_data = None
        
        # Create the main window
        self.root = tk.Tk()
        self.root.title("Number Drawing App")
        
        # Create canvas for drawing
        self.canvas = tk.Canvas(self.root, width=self.width, height=self.height, bg='white')
        self.canvas.pack()
        
        # Create PIL Image for storing the drawing
        self.image = Image.new('L', (self.width, self.height), 'white')
        self.draw = ImageDraw.Draw(self.image)
        
        # Bind mouse events
        self.canvas.bind('<B1-Motion>', self.paint)
        self.canvas.bind('<ButtonPress-1>', self.start_paint)
        
        # Track last position
        self.last_x = None
        self.last_y = None
        
        # Create button frame
        button_frame = tk.Frame(self.root)
        button_frame.pack()
        
        # Create buttons
        reset_btn = tk.Button(button_frame, text="Reset", command=self.reset, width=10)
        reset_btn.pack(side=tk.LEFT, padx=5, pady=5)
        
        submit_btn = tk.Button(button_frame, text="Submit", command=self.submit, width=10)
        submit_btn.pack(side=tk.LEFT, padx=5, pady=5)
        
    def start_paint(self, event):
        self.last_x = event.x
        self.last_y = event.y
        
    def paint(self, event):
        if self.last_x and self.last_y:
            # Draw on canvas
            self.canvas.create_line(self.last_x, self.last_y, event.x, event.y,
                                   width=8, fill='black', capstyle=tk.ROUND, smooth=True)
            
            # Draw on PIL image
            self.draw.line([self.last_x, self.last_y, event.x, event.y], 
                          fill='black', width=8)
            
        self.last_x = event.x
        self.last_y = event.y
        
    def reset(self):
        # Clear canvas
        self.canvas.delete('all')
        
        # Reset PIL image
        self.image = Image.new('L', (self.width, self.height), 'white')
        self.draw = ImageDraw.Draw(self.image)
        
        # Reset last position
        self.last_x = None
        self.last_y = None
        
        print("Canvas reset!")
        
    def submit(self):
        # Convert image to numpy array
        # Invert colors so drawing is white on black (common for digit recognition)
        self.drawing_data = np.array(self.image)
        self.drawing_data = 255 - self.drawing_data  # Invert: black becomes white, white becomes black
        
        print("Drawing submitted!")
        print(f"Array shape: {self.drawing_data.shape}")
        print(f"Array dtype: {self.drawing_data.dtype}")
        print(f"Min value: {self.drawing_data.min()}, Max value: {self.drawing_data.max()}")
        
        # Close the window
        self.root.quit()
        self.root.destroy()
        
    def run(self):
        self.root.mainloop()
        return self.drawing_data
    
    def get_data(self):
        return self.drawing_data


# Function to easily use in Jupyter
def draw_number(width=280, height=280):
    """
    Opens a window to draw a number.
    Returns a numpy array of the drawing.
    
    Parameters:
    - width: Width of the drawing canvas (default: 280)
    - height: Height of the drawing canvas (default: 280)
    
    Returns:
    - numpy array with shape (height, width), values 0-255
    """
    app = DrawingApp(width, height)
    data = app.run()
    return data


# Example usage (uncomment to test):
if __name__ == "__main__":
    drawing = draw_number()
    if drawing is not None:
        print("\nFinal array statistics:")
        print(f"Shape: {drawing.shape}")
        print(f"Non-zero pixels: {np.count_nonzero(drawing)}")