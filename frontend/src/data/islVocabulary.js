// Copied from Member 2's handoff (label_mapping.json + isl_vocabulary.json). Do not edit by hand.
// Backend later: map_text_to_isl() in isl_preprocess.py does this mapping; this copy only powers demo mode.
// Union of labels in the active 55-class and 12-class camera checkpoints.
export const ISL_SIGN_LABELS = [
  "Bank", "Bird", "Black", "Boy", "Brother", "Car", "Cell phone", "Court", "Cow", "Death",
  "Dog", "Election", "Fall", "Fan", "Father", "Girl", "Good Morning", "Hat", "Hello", "House",
  "I", "Monday", "Paint", "Pen", "Priest", "Red", "Shoes", "Store or Shop", "Summer", "T-Shirt",
  "Teacher", "Thank you", "Time", "White", "Window", "Year", "big large", "deaf", "doctor", "dry",
  "good", "happy", "hospital", "hot", "it", "long", "loud", "new", "police", "quiet", "short",
  "sick", "small little", "train ticket", "you (plural)", "Camera", "Clock", "Computer", "Ex. Monsoon",
  "Lamp", "Laptop", "Radio", "Screen", "Season", "Spring", "Television", "Winter",
]

// Word -> clip filename (from isl_vocabulary.json). Clips are played from /sign_clips/ (see frontend/public).
export const ISL_CLIPS = {"bank": "bank.mp4", "bird": "bird.mp4", "black": "black.mp4", "boy": "boy.mp4", "brother": "brother.mp4", "car": "car.mp4", "cell phone": "cell_phone.mp4", "court": "court.mp4", "cow": "cow.mp4", "death": "death.mp4", "dog": "dog.mp4", "election": "election.mp4", "fall": "fall.mp4", "fan": "fan.mp4", "father": "father.mp4", "girl": "girl.mp4", "good morning": "good_morning.mp4", "hat": "hat.mp4", "hello": "hello.mp4", "house": "house.mp4", "i": "i.mp4", "monday": "monday.mp4", "paint": "paint.mp4", "pen": "pen.mp4", "priest": "priest.mp4", "red": "red.mp4", "shoes": "shoes.mp4", "store or shop": "store_or_shop.mp4", "summer": "summer.mp4", "t-shirt": "tshirt.mp4", "teacher": "teacher.mp4", "thank you": "thank_you.mp4", "time": "time.mp4", "white": "white.mp4", "window": "window.mp4", "year": "year.mp4", "big large": "big_large.mp4", "dry": "dry.mp4", "good": "good.mp4", "happy": "happy.mp4", "hot": "hot.mp4", "it": "it.mp4", "long": "long.mp4", "loud": "loud.mp4", "new": "new.mp4", "quiet": "quiet.mp4", "short": "short.mp4", "small little": "small_little.mp4", "train ticket": "train_ticket.mp4", "you (plural)": "you_plural.mp4", "doctor": "doctor.mp4", "hospital": "hospital.mp4", "deaf": "deaf.mp4", "police": "police.mp4", "sick": "sick.mp4"}
export const ISL_VOCABULARY = new Set(Object.keys(ISL_CLIPS))

// Everyday alternatives that clearly mean the same sign. Deliberately NOT included: mother->father and
// sister->brother from the handoff, because those would show a different person's sign as if it were correct.
export const ISL_ALIASES = { hi: 'hello', hey: 'hello', thanks: 'thank you', dad: 'father', big: 'big large', large: 'big large',
  small: 'small little', little: 'small little', shop: 'store or shop', store: 'store or shop', phone: 'cell phone', cellphone: 'cell phone', tshirt: 't-shirt',
  banks: 'bank', birds: 'bird', boys: 'boy', brothers: 'brother', cars: 'car', cows: 'cow', dogs: 'dog', fans: 'fan', fathers: 'father',
  girls: 'girl', hats: 'hat', houses: 'house', pens: 'pen', priests: 'priest', teachers: 'teacher', windows: 'window', years: 'year',
  doctors: 'doctor', hospitals: 'hospital', 'train tickets': 'train ticket', 'cell phones': 'cell phone', stores: 'store or shop', shops: 'store or shop' }
