import { initializeApp } from "firebase/app"
import { getAuth } from "firebase/auth"
import { getDatabase } from "firebase/database"

const firebaseConfig = {
  apiKey: "AIzaSyD5DpWy0CGAtI2rEF0x6C8322RFQb2hu8o",
  authDomain: "api-sec-434ee.firebaseapp.com",
  databaseURL: "https://api-sec-434ee-default-rtdb.firebaseio.com",
  projectId: "api-sec-434ee",
  storageBucket: "api-sec-434ee.firebasestorage.app",
  messagingSenderId: "861102996530",
  appId: "1:861102996530:web:e04bb4c83a6a9cdf8e902b",
  measurementId: "G-ZCQG1BF3BQ",
}

const app = initializeApp(firebaseConfig)
export const auth = getAuth(app)
export const database = getDatabase(app)
export default app
