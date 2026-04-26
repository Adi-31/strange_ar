class BaseSpell:
    def __init__(self):
        self.active = False
        self.frame_count = 0

    def start(self):
        self.active = True
        self.frame_count = 0

    def stop(self):
        self.active = False

    def update(self, hand_data, tracker, overlay, particle_system):
        raise NotImplementedError

    def reset(self):
        self.active = False
        self.frame_count = 0
